"""End-to-end smoke test for the ``agents`` layer against a real model.

Unit tests mock ``LLMClient.complete``; this script exercises an actual endpoint:
two conversational turns that force tool calls, then a deterministic offline
check of the ``ABORTED`` path.

Usage:
    .venv/bin/python scripts/smoke_agent.py             # offline check + live turns
    .venv/bin/python scripts/smoke_agent.py --offline   # no network

Reads provider settings from ``.env`` / the environment. Exit code 0 means all
checks passed; 1 means a turn failed or history was malformed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import bootstrap  # noqa: E402,F401  (must precede every litellm import)

from agents import Agent, ChatSession, RunStatus  # noqa: E402
from cli.console import print_compaction_event  # noqa: E402
from client.llm_client import LLMClient  # noqa: E402
from core.config import Settings  # noqa: E402
from core.stdio import use_utf8_streams  # noqa: E402
from core.errors import LLMToolLoopError  # noqa: E402
from tools.demo_weather import WEATHER_TOOL, get_weather  # noqa: E402
from tools.web import GET_TIME_TOOL, get_time  # noqa: E402


def offline_checks() -> bool:
    """Deterministic: a max-agent-loop hard stop returns ABORTED and keeps the partial transcript."""
    fake = mock.Mock()
    fake.complete.side_effect = LLMToolLoopError(
        "boom",
        stop_reason="max_agent_loop",
        messages=[
            {"role": "system", "content": "x"},
            {"role": "user", "content": "y"},
        ],
        iterations=2,
        tool_calls_made=1,
    )
    session = ChatSession(cast(LLMClient, fake), Agent(instructions="x"))
    run = session.send("y")

    if run.status is not RunStatus.ABORTED or run.stop_reason != "max_agent_loop":
        print(f"[offline] FAIL: status={run.status.value} stop_reason={run.stop_reason}")
        return False
    expected = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    if session.history != expected:
        print(f"[offline] FAIL: history={session.history}")
        return False
    print("[offline] OK: abort path commits the partial transcript")
    return True


def live_checks(settings: Settings) -> bool:
    client = LLMClient(settings)
    agent = Agent(
        instructions="You are a helpful assistant. Call tools when asked, then answer briefly.",
        tools=[WEATHER_TOOL, GET_TIME_TOOL],
        handlers={"get_weather": get_weather, "get_time": get_time},
    )
    session = ChatSession(client, agent, on_compaction_event=print_compaction_event)

    run1 = session.send("Use get_weather for Lisbon, then answer in one sentence.")
    print(f"[live 1] status={run1.status.value} iterations={run1.iterations} tool_calls={run1.tool_calls_made}")
    print(f"[live 1] history roles={[message['role'] for message in session.history]}")

    run2 = session.send("Now call get_time and tell me the time.")
    print(f"[live 2] status={run2.status.value} iterations={run2.iterations} tool_calls={run2.tool_calls_made}")
    print(f"[live 2] history roles={[message['role'] for message in session.history]}")

    ok = True
    if not session.history or session.history[0]["role"] != "system":
        print("[live] FAIL: the system message is not first in history")
        ok = False
    if not any(message["role"] == "tool" for message in session.history):
        print("[live] WARN: the model never called a tool; tool loop unverified")
    if RunStatus.FAILED in (run1.status, run2.status):
        print("[live] FAIL: a turn failed (see log output above)")
        ok = False
    if ok:
        print("[live] OK: two turns persisted, tools exercised")
    return ok


def main() -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="run offline checks only; no network")
    args = parser.parse_args()

    ok = offline_checks()
    if args.offline:
        return 0 if ok else 1

    settings = Settings(_cli_parse_args=[])
    print(f"[config] model={settings.model_name} api_base={settings.api_base or settings.llm_host}")
    ok = live_checks(settings) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
