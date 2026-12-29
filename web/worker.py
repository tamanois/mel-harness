"""One web run per worker process: JSON-RPC commands in, events out, both newline-delimited JSON.

The server (``web/workers.py``) spawns one of these per run so a crash or a hard
stop can never take the web app down. Wire protocol (JSON lines, one object per line):

- command (server → worker):
  ``{"jsonrpc": "2.0", "id": 1, "method": "run"|"pause"|"resume"|"stop"|"inject"|"resolve_approval"|"resolve_plan_answers", "params": {...}}``
- reply (worker → server):
  ``{"jsonrpc": "2.0", "id": 1, "result": {...}}`` or ``{"jsonrpc": "2.0", "id": 1, "error": "..."}``
- event (worker → server):
  ``{"jsonrpc": "2.0", "method": "event", "params": {...}}`` where ``params`` is a
  :mod:`web.events` payload; ``run_finished`` always closes a run.

``run`` starts the :class:`web.runner.Runner` on a background thread; every
further command takes effect at the next assistant-turn boundary. When the run
finishes, the worker exits — one worker serves exactly one run — so its SSE
stream closes and no process outlives the run.
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import signal
import sys
import threading
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import bootstrap  # noqa: E402,F401  (must precede every litellm import)

from core.config import Settings  # noqa: E402
from core.logging_setup import configure_logging  # noqa: E402
from web import events, log_stream  # noqa: E402
from web.runner import Runner  # noqa: E402

LOGGER = logging.getLogger("web.worker")

#: Per-run autonomy overrides the server may send (app.py validates the values);
#: anything else in ``overrides`` is ignored, never copied into a frozen Settings.
_OVERRIDABLE_FIELDS = ("llm_agent_exec_mode", "llm_agent_plan_mode", "llm_agent_task_reviewer_mode")


def _apply_overrides(settings: Settings, overrides: Any) -> Settings:
    """The settings with the wire-valid autonomy overrides applied."""
    if not isinstance(overrides, dict):
        return settings
    update = {
        field: overrides[field]
        for field in _OVERRIDABLE_FIELDS
        if isinstance(overrides.get(field), str)
    }
    return settings.model_copy(update=update) if update else settings


def _attachment_list(value: Any) -> list[str]:
    """Coerce the wire attachment ids to a clean list of non-empty strings."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item.strip()]


class _StdoutSink:
    """Captures the CLI helpers' phase banners away from the event channel.

    The runner reuses the CLI's phase machinery, which prints to stdout; the wire
    protocol owns the real stdout, so the run thread prints into this sink instead
    and the lines land in the worker log (the event ``emit`` closure holds its own
    reference to the stdout captured before the redirect).
    """

    def write(self, text: str) -> int:
        if text and text.strip():
            LOGGER.debug("cli stdout: %s", text.rstrip("\n"))
        return len(text)

    def flush(self) -> None:
        return None


def main() -> int:
    settings = Settings(_cli_parse_args=[], _env_file=None)
    configure_logging(settings)
    stdout = sys.stdout
    write_lock = threading.Lock()

    def write(payload: dict[str, Any]) -> None:
        line = json.dumps(payload)
        with write_lock:
            stdout.write(line + "\n")
            stdout.flush()

    def emit(event: dict[str, Any]) -> None:
        # The run lifecycle drives the log file: run_started opens the per-run
        # tee, run_finished closes it, everything in between lands in both the
        # event stream and that file.
        kind = event.get("type")
        if kind == events.KIND_RUN_STARTED:
            bridge.note_run(str(event.get("task_id") or ""), str(event.get("run_id") or ""))
        elif kind in (events.KIND_RUN_FINISHED,):
            bridge.close_run()
        write({"jsonrpc": "2.0", "method": "event", "params": event})

    bridge = log_stream.install(emit, tasks_root=Path(str(settings.llm_agent_dir)).resolve())
    runner = Runner(settings, emit)
    running = threading.Event()
    finished = threading.Event()
    #: The server's escalation (SIGTERM after the stop grace) asks the worker to
    #: cancel the run's work and exit even if the run thread is stuck in a call.
    shutdown = threading.Event()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        shutdown.set()

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):  # pragma: no cover - not the main thread
        pass

    def execute(
        goal: str,
        task_id: str = "",
        resume: bool = False,
        replan: bool = False,
        review_only: bool = False,
        attachments: tuple[str, ...] = (),
    ) -> None:
        try:
            with contextlib.redirect_stdout(_StdoutSink()):
                status = runner.run(
                    goal,
                    task_id=task_id,
                    resume=resume,
                    replan=replan,
                    review_only=review_only,
                    attachments=attachments,
                )
            LOGGER.info("web run finished status=%s task=%s", status, runner.task_id)
        except Exception:  # noqa: BLE001 - the loop must survive its run thread
            LOGGER.exception("web run crashed")
        finally:
            running.clear()
            finished.set()

    # One worker serves exactly one run: read stdin on a daemon thread so the
    # main loop can notice the run ending and exit (closing the run's SSE).
    lines: queue.Queue[str | None] = queue.Queue()

    def read_stdin() -> None:
        try:
            for raw in sys.stdin:
                lines.put(raw)
        finally:
            lines.put(None)

    threading.Thread(target=read_stdin, daemon=True, name="web-stdin").start()

    while True:
        if shutdown.is_set():
            # SIGTERM from the server: cancel everything this run started and give
            # the run thread a moment to record its stop before the process exits.
            LOGGER.info("worker shutting down on SIGTERM")
            runner.stop()
            finished.wait(timeout=2.0)
            return 0
        try:
            raw = lines.get(timeout=0.2)
        except queue.Empty:
            if finished.is_set():
                return 0
            continue
        if raw is None:
            return 0
        line = raw.strip()
        if not line:
            continue
        if finished.is_set():
            # The run already ended; this worker has nothing left to serve.
            return 0
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict):
            continue
        method = str(message.get("method", ""))
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        request_id = message.get("id")
        reply: dict[str, Any]
        if method == "run":
            goal = str(params.get("goal", ""))
            resume = bool(params.get("resume"))
            review_only = bool(params.get("review_only"))
            attachments = _attachment_list(params.get("attachments"))
            if running.is_set():
                reply = {"error": "a run is already active"}
            elif not (goal.strip() or attachments or resume or review_only):
                reply = {"error": "a run needs a goal, attachments, or resume to continue"}
            else:
                # One worker serves one run: swapping the runner here applies the
                # per-run overrides before the run thread touches it.
                runner = Runner(_apply_overrides(settings, params.get("overrides")), emit)
                running.set()
                threading.Thread(
                    target=execute,
                    args=(goal, str(params.get("task_id", "")), resume),
                    kwargs={
                        "replan": bool(params.get("replan")),
                        "review_only": review_only,
                        "attachments": tuple(attachments),
                    },
                    daemon=True,
                    name="web-run",
                ).start()
                reply = {"result": {"started": True}}
        elif method == "pause":
            runner.pause()
            reply = {"result": {"ok": True}}
        elif method == "resume":
            runner.resume()
            reply = {"result": {"ok": True}}
        elif method == "stop":
            runner.stop()
            reply = {"result": {"ok": True}}
        elif method == "inject":
            runner.inject(
                str(params.get("text", "")),
                attachments=_attachment_list(params.get("attachments")),
            )
            reply = {"result": {"ok": True}}
        elif method == "resolve_approval":
            try:
                landed = runner.resolve_approval(
                    str(params.get("nonce", "")), str(params.get("decision", ""))
                )
            except ValueError as exc:
                reply = {"error": str(exc)}
            else:
                reply = {"result": {"ok": landed}} if landed else {"error": "unknown approval nonce"}
        elif method == "resolve_plan_answers":
            answers = params.get("answers")
            try:
                landed = runner.resolve_plan_answers(
                    str(params.get("nonce", "")),
                    answers if isinstance(answers, list) else [],
                )
            except ValueError as exc:
                reply = {"error": str(exc)}
            else:
                reply = (
                    {"result": {"ok": landed}}
                    if landed
                    else {"error": "unknown plan questions nonce"}
                )
        else:
            reply = {"error": f"unknown method {method!r}"}
        if request_id is not None:
            write({"jsonrpc": "2.0", "id": request_id, **reply})


if __name__ == "__main__":
    raise SystemExit(main())
