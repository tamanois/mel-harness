"""One scheduled job run per worker process: JSON-RPC lines on stdin, events out.

The server spawns ``python -m web.job_worker`` per fire so a crash or a hard
stop in a job can never take the web app down (same isolation as ``web.worker``).
Protocol (newline-delimited JSON):

- command: ``{"jsonrpc": "2.0", "id": 1, "method": "run_job", "params": {"job": {...},
  "run_id": "...", "trigger": "schedule"}}`` or ``{"method": "stop", ...}``
- reply:   ``{"jsonrpc": "2.0", "id": 1, "result": {...}}`` / ``{"error": "..."}``
- event:   ``{"jsonrpc": "2.0", "method": "event", "params": {"type":
  "job_run_finished", "job_id": "...", "run_id": "...", "status": "..."}}``

The worker exits after its one job run (or on SIGTERM, cancelling the run's
cancel scope so a stop ends it at the next boundary).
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

from agents.jobs import Job  # noqa: E402
from core.cancel import CancelScope  # noqa: E402
from core.config import Settings  # noqa: E402
from core.logging_setup import configure_logging  # noqa: E402
from web.job_runner import run_job  # noqa: E402

LOGGER = logging.getLogger("web.job_worker")


class _StdoutSink:
    """Routes the CLI helpers' stdout to the log so the wire protocol owns stdout."""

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

    cancel = CancelScope()
    running = threading.Event()
    finished = threading.Event()
    shutdown = threading.Event()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        shutdown.set()
        cancel.cancel()

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):  # pragma: no cover - not the main thread
        pass

    def execute(job: Job, run_id: str, trigger: str) -> None:
        try:
            with contextlib.redirect_stdout(_StdoutSink()):
                run = run_job(
                    job,
                    settings=settings,
                    run_id=run_id,
                    trigger=trigger,
                    cancel=cancel,
                )
            write(
                {
                    "jsonrpc": "2.0",
                    "method": "event",
                    "params": {
                        "type": "job_run_finished",
                        "job_id": run.job_id,
                        "run_id": run.run_id,
                        "status": run.status,
                    },
                }
            )
            LOGGER.info("job worker finished status=%s job=%s", run.status, run.job_id)
        except Exception:  # noqa: BLE001 - the loop must survive its run thread
            LOGGER.exception("job worker crashed")
        finally:
            running.clear()
            finished.set()

    lines: queue.Queue[str | None] = queue.Queue()

    def read_stdin() -> None:
        try:
            for raw in sys.stdin:
                lines.put(raw)
        finally:
            lines.put(None)

    threading.Thread(target=read_stdin, daemon=True, name="job-stdin").start()

    while True:
        if shutdown.is_set():
            LOGGER.info("job worker shutting down on SIGTERM")
            cancel.cancel()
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
        if method == "run_job":
            raw_job = params.get("job")
            if not isinstance(raw_job, dict):
                reply = {"error": "run_job needs a job object"}
            else:
                job = Job.from_dict(raw_job)
                if not job.id or not job.goal.strip():
                    reply = {"error": "job needs an id and a goal"}
                elif running.is_set():
                    reply = {"error": "a job run is already active"}
                else:
                    running.set()
                    threading.Thread(
                        target=execute,
                        args=(
                            job,
                            str(params.get("run_id", "")),
                            str(params.get("trigger", "schedule")),
                        ),
                        daemon=True,
                        name="job-run",
                    ).start()
                    reply = {"result": {"started": True}}
        elif method == "stop":
            cancel.cancel()
            reply = {"result": {"ok": True}}
        else:
            reply = {"error": f"unknown method {method!r}"}
        if request_id is not None:
            write({"jsonrpc": "2.0", "id": request_id, **reply})


if __name__ == "__main__":
    raise SystemExit(main())
