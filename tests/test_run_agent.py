"""Settings → Agent mapping for the run_agent entry point. No network."""

from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from agents import RunResult, RunStatus, investigator, planner
from agents.evidence import EvidenceSink
from agents.memory import MemoryStore
from agents.skills import SkillStore
from agents.tasks import TaskLayout
from chromadb.api.types import EmbeddingFunction
from cli import run_agent
from cli.run_agent import DEFAULT_INSTRUCTIONS, build_agent, build_session
from tools.skill import SAVE_SKILL_DELEGATION_INSTRUCTIONS, SKILLS_INSTRUCTIONS
from tools.global_memory import MEMORY_FALLBACK_QUERY, MEMORY_QUERY_MAX_CHARS
from client.tool_loop import Compaction, LoopProgress
from core.cancel import CancelScope
from core.config import Settings
from tests import support
from tools import web as web_tools
from tools.execution import EXEC_TOOL, JOB_TOOL, TASK_STORAGE_ENV, WORKSPACE_ENV
from tools.files import FileTools, TOOL_SCHEMAS
from tools.files.checklist import CHECKLIST_TOOL
from tools.files.paths import PathSandbox
from tools.spec import ToolSet, ToolSpec
from tools.vision import DESCRIBE_IMAGE_TOOL


def _settings(**overrides: Any) -> Settings:
    # BROWSER_MCP_COMMAND and COMPUTER_MCP_COMMAND default to real spawns; unit
    # tests blank them and opt in explicitly where they exercise the tool.
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        # No real retry backoff: a failing completion must fail on the first try.
        "num_retries": 0,
        "browser_mcp_command": "",
        "computer_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return support.settings(**values)


def _patch_durable_stores(case: unittest.TestCase) -> None:
    """Keep the Chroma-backed stores out of the CLI dispatch tests.

    ``_run_goal`` / ``_review_only`` open global memory and the skills library on
    every call; each store costs ~0.3 s to start (SQLite + HNSW setup) and these
    tests assert on phase dispatch, never on the stores.
    """
    for name in ("_global_memory", "_skills"):
        patcher = mock.patch.object(run_agent, name, return_value=None)
        patcher.start()
        case.addCleanup(patcher.stop)


def _browser_toolset(*names: str) -> ToolSet:
    """A fake MCP toolset: enough names to prove the browser is alive."""
    return ToolSet.of(
        *[
            ToolSpec.from_schema(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": "",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                lambda **kwargs: {},
            )
            for name in names
        ]
    )


def _computer_toolset(*names: str) -> ToolSet:
    """A fake Cua MCP toolset: enough names to prove the computer driver is alive."""
    return ToolSet.of(
        *[
            ToolSpec.from_schema(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": "",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                lambda **kwargs: {},
            )
            for name in names
        ]
    )


class _FakeGlobalMemory:
    """In-memory stand-in for the Chroma store used by build_agent tests."""

    def __init__(
        self,
        results: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = list(results or [])
        self.error = error
        self.queries: list[str] = []

    def recall(self, query: str) -> dict[str, Any]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return {
            "action": "recall",
            "results": list(self.results),
            "count": len(self.results),
            "truncated": False,
        }


class BuildAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_tools_are_enabled_by_default(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            web_search_url="http://searx.test/search",
            web_fetch_url="http://crawler.test/fetch",
        )
        agent = build_agent(settings, runtime_root=Path(self._tmp.name))
        self.assertIsNotNone(agent.tools)
        names = [tool["function"]["name"] for tool in agent.tools]
        disabled = {
            name.strip()
            for name in settings.llm_agent_tool_disabled.split(",")
            if name.strip()
        }
        expected = [
            name
            for name in [
                tool["function"]["name"]
                for tool in [
                    web_tools.GET_TIME_TOOL,
                    web_tools.WEB_SEARCH_TOOL,
                    web_tools.WEB_FETCH_TOOL,
                    web_tools.BROWSER_FETCH_TOOL,
                    *TOOL_SCHEMAS,
                    DESCRIBE_IMAGE_TOOL,
                    EXEC_TOOL,
                    JOB_TOOL,
                ]
            ]
            if name not in disabled
        ]
        self.assertEqual(names, expected)
        self.assertIn("exec_command", names)
        self.assertIn("describe_image", names)
        self.assertIn("job", names)
        # Every declared schema needs a handler or complete() raises ValueError.
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_limited_instructions_forbid_absolute_paths(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_access_mode="limited"),
            runtime_root=Path(self._tmp.name),
        )

        self.assertIn("never attempt absolute paths", agent.instructions)
        self.assertIn("create a dedicated folder", agent.instructions)

    def test_full_access_instructions_allow_absolute_paths(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_access_mode="full"),
            runtime_root=Path(self._tmp.name),
        )

        self.assertIn("absolute paths anywhere on the system", agent.instructions)
        self.assertIn("create a dedicated folder", agent.instructions)

    def test_browser_explore_is_offered_when_the_command_is_set(self) -> None:
        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ):
            agent = build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
                )
            )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("browser_explore", names)
        self.assertNotIn("browser_navigate", names)
        self.assertIn("browser_explore", agent.handlers or {})

    def test_the_executor_delegates_and_the_subagent_owns_the_screenshot_rule(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
            llm_agent_browser_auto_describe=False,
        )
        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ):
            agent = build_agent(settings)
            file_tools = FileTools(settings.llm_agent_dir)
            evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
            subagent = run_agent._browser_agent(
                settings, file_tools, evidence, _browser_toolset("browser_navigate")
            )

        # The executor delegates and does not carry the raw browser workflow.
        self.assertIn("browser_explore", agent.instructions)
        self.assertNotIn("browser_take_screenshot", agent.instructions)
        # The sub-agent owns navigate -> screenshot -> describe_image.
        self.assertIn("browser_take_screenshot", subagent.instructions)
        self.assertIn("describe_image", subagent.instructions)
        self.assertIn("browser_snapshot alone", subagent.instructions)
        self.assertIn("page shows as data", subagent.instructions)

    def test_browser_explore_is_absent_when_the_server_yields_no_tools(self) -> None:
        with mock.patch.object(run_agent, "browser_tools", return_value=ToolSet()):
            agent = build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
                )
            )

        self.assertNotIn("browser_explore", agent.instructions)
        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("browser_explore", names)

    def test_no_browser_explore_without_a_command(self) -> None:
        agent = build_agent(_settings(llm_agent_dir=self.agent_dir))

        self.assertNotIn("browser_explore", agent.instructions)
        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("browser_explore", names)

    def test_the_default_command_is_used_when_the_setting_is_not_overridden(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = support.settings(
                api_key="none",
                model_name="test-model",
                llm_agent_dir=self.agent_dir,
            )
        self.assertEqual(
            settings.browser_mcp_command,
            "npx --yes @playwright/mcp@0.0.86 --browser chromium",
        )

        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ) as spawn:
            agent = build_agent(settings)

        spawn.assert_called_once()
        self.assertEqual(spawn.call_args.args[0], settings.browser_mcp_command)
        self.assertIn("browser_explore", agent.instructions)

    def test_browser_is_not_spawned_when_the_tool_is_denied(self) -> None:
        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ) as spawn:
            agent = build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
                    llm_agent_tool_deny="browser_explore",
                )
            )

        spawn.assert_not_called()
        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("browser_explore", names)

    def test_browser_is_not_spawned_when_the_tool_is_disabled(self) -> None:
        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ) as spawn:
            agent = build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
                    llm_agent_tool_disabled="browser_explore",
                )
            )

        spawn.assert_not_called()
        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("browser_explore", names)
        self.assertNotIn(
            run_agent.EXECUTOR_TOOL_INSTRUCTIONS["browser_explore"], agent.instructions
        )

    def test_browser_is_not_spawned_when_only_omits_it(self) -> None:
        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ) as spawn:
            build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
                    llm_agent_tool_only="read_file",
                )
            )

        spawn.assert_not_called()

    def test_computer_use_is_offered_when_the_command_is_set(self) -> None:
        with mock.patch.object(
            run_agent, "computer_tools", return_value=_computer_toolset("get_window_state")
        ):
            agent = build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    computer_mcp_command="cua-driver mcp",
                    llm_agent_tool_disabled="",
                )
            )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("computer_use", names)
        # Raw MCP tools stay in the sub-agent; only computer_use reaches the executor.
        self.assertNotIn("get_window_state", names)
        self.assertIn(run_agent.COMPUTER_DELEGATION_INSTRUCTIONS, agent.instructions)

    def test_the_executor_delegates_computer_use(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            computer_mcp_command="cua-driver mcp",
            llm_agent_tool_disabled="",
        )
        with mock.patch.object(
            run_agent, "computer_tools", return_value=_computer_toolset("get_window_state")
        ):
            agent = build_agent(settings)
            file_tools = FileTools(settings.llm_agent_dir)
            evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
            subagent = run_agent._computer_agent(
                settings, file_tools, evidence, _computer_toolset("get_window_state")
            )

        # The executor delegates; the raw Cua tools never enter its instructions.
        self.assertIn("computer_use", agent.instructions)
        self.assertNotIn("get_window_state", agent.instructions)
        # The sub-agent owns the screen-read -> describe workflow.
        self.assertIn("get_window_state", subagent.instructions)

    def test_computer_use_is_absent_when_disabled(self) -> None:
        with mock.patch.object(run_agent, "computer_tools") as spawn:
            agent = build_agent(_settings(llm_agent_dir=self.agent_dir))

        spawn.assert_not_called()
        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("computer_use", names)
        self.assertNotIn(run_agent.COMPUTER_DELEGATION_INSTRUCTIONS, agent.instructions)

    def test_computer_is_not_spawned_when_the_tool_is_denied(self) -> None:
        with mock.patch.object(
            run_agent, "computer_tools", return_value=_computer_toolset("get_window_state")
        ) as spawn:
            build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    computer_mcp_command="cua-driver mcp",
                    llm_agent_tool_deny="computer_use",
                )
            )

        spawn.assert_not_called()

    def test_computer_is_not_spawned_when_the_tool_is_disabled(self) -> None:
        with mock.patch.object(
            run_agent, "computer_tools", return_value=_computer_toolset("get_window_state")
        ) as spawn:
            agent = build_agent(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    computer_mcp_command="cua-driver mcp",
                    llm_agent_tool_disabled="computer_use",
                )
            )

        spawn.assert_not_called()
        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("computer_use", names)
        self.assertNotIn(
            run_agent.EXECUTOR_TOOL_INSTRUCTIONS["computer_use"], agent.instructions
        )

    def test_a_disabled_tool_removes_its_prompt_but_keeps_its_sibling(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_tool_disabled="job",
            ),
            runtime_root=Path(self._tmp.name),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("job", names)
        self.assertIn("exec_command", names)
        self.assertNotIn(run_agent.EXECUTOR_TOOL_INSTRUCTIONS["job"], agent.instructions)
        self.assertIn(
            run_agent.EXECUTOR_TOOL_INSTRUCTIONS["exec_command"], agent.instructions
        )

    def test_disabled_exec_mode_is_not_offered(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_exec_mode="disabled"),
            runtime_root=Path(self._tmp.name),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("exec_command", names)
        self.assertNotIn("job", names)
        self.assertNotIn("exec_command", agent.handlers or {})

    def test_job_tool_is_omitted_without_a_task_runtime(self) -> None:
        agent = build_agent(_settings(llm_agent_dir=self.agent_dir))

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("exec_command", names)
        self.assertNotIn("job", names)

    def test_unconfigured_web_tools_are_not_offered(self) -> None:
        agent = build_agent(_settings(llm_agent_dir=self.agent_dir))

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("web_search", names)
        self.assertNotIn("web_fetch", names)
        self.assertIn("get_time", names)
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_vision_tool_is_offered_by_default(self) -> None:
        agent = build_agent(_settings(llm_agent_dir=self.agent_dir))

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("describe_image", names)
        self.assertIn("describe_image", agent.handlers or {})

    def test_vision_tool_can_be_denied(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_tool_deny="describe_image",
            )
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("describe_image", names)
        self.assertNotIn("describe_image", agent.handlers or {})

    def test_web_handlers_use_the_configured_endpoint(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                web_search_url="http://searx.test/search",
                web_timeout=7,
            )
        )
        response = mock.Mock()
        response.json.return_value = {"results": []}

        with mock.patch.object(web_tools.requests, "get", return_value=response) as get:
            (agent.handlers or {})["web_search"]("x")

        self.assertEqual(get.call_args.args[0], "http://searx.test/search")
        self.assertEqual(get.call_args.kwargs["timeout"], 7)

    def test_tools_can_be_disabled(self) -> None:
        agent = build_agent(_settings(llm_agent_tools=False))
        self.assertIsNone(agent.tools)
        self.assertIsNone(agent.handlers)

    def test_the_exec_tool_receives_the_narration_reader(self) -> None:
        def read() -> str:
            return "hello"

        with mock.patch.object(run_agent, "exec_tools", return_value=ToolSet()) as exec_tools:
            build_agent(_settings(llm_agent_dir=self.agent_dir), narration=read)

        self.assertIs(exec_tools.call_args.kwargs["narration"], read)

    def test_exec_tools_receive_task_storage_env_and_routed_sandbox(self) -> None:
        task_root = Path(self._tmp.name) / "task-storage"
        file_tools = FileTools(
            self.agent_dir, task_root=task_root, access_mode="limited"
        )
        evidence = EvidenceSink(
            file_tools.task_sandbox or file_tools.sandbox,
            "evidence",
            logical_prefix=".task/",
        )
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_access_mode="limited",
            llm_agent_exec_mode="dangerous",
        )
        with mock.patch.object(run_agent, "exec_tools", return_value=ToolSet()) as exec_tools:
            run_agent.build_toolset(settings, file_tools, evidence)

        kwargs = exec_tools.call_args.kwargs
        self.assertIs(kwargs["sandbox"], file_tools.sandbox)
        self.assertEqual(
            kwargs["env"],
            {
                WORKSPACE_ENV: str(self.agent_dir.resolve()),
                TASK_STORAGE_ENV: str(task_root.resolve()),
            },
        )

    def test_exec_env_omits_task_storage_without_a_task_root(self) -> None:
        file_tools = FileTools(self.agent_dir, access_mode="limited")
        evidence = EvidenceSink(file_tools.sandbox, "evidence")
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_access_mode="limited",
            llm_agent_exec_mode="dangerous",
        )
        with mock.patch.object(run_agent, "exec_tools", return_value=ToolSet()) as exec_tools:
            run_agent.build_toolset(settings, file_tools, evidence)

        env = exec_tools.call_args.kwargs["env"]
        self.assertEqual(env, {WORKSPACE_ENV: str(self.agent_dir.resolve())})
        self.assertNotIn(TASK_STORAGE_ENV, env)

    def test_exec_prompt_names_the_task_storage_env_var(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_access_mode="limited",
                llm_agent_exec_mode="dangerous",
            ),
            task_root=Path(self._tmp.name) / "task-storage",
            runtime_root=Path(self._tmp.name) / "runtime",
        )

        self.assertIn(
            run_agent.EXECUTOR_TOOL_INSTRUCTIONS["exec_command"], agent.instructions
        )
        self.assertIn(TASK_STORAGE_ENV, agent.instructions)
        self.assertIn(WORKSPACE_ENV, agent.instructions)

    def test_exec_prompt_is_absent_when_exec_is_disabled(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_exec_mode="disabled"),
            runtime_root=Path(self._tmp.name),
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("exec_command", names)
        self.assertNotIn(TASK_STORAGE_ENV, agent.instructions)

    def test_checklist_tool_is_only_offered_when_a_plan_is_present(self) -> None:
        plain = build_agent(_settings(llm_agent_dir=self.agent_dir))
        planned = build_agent(
            _settings(llm_agent_dir=self.agent_dir),
            state_target="plans/p.state.md",
        )

        self.assertNotIn("tick_checklist_item", plain.handlers or {})
        self.assertNotIn("checklist_status", plain.handlers or {})
        self.assertIn("tick_checklist_item", planned.handlers or {})
        self.assertIn("checklist_status", planned.handlers or {})
        plain_names = [tool["function"]["name"] for tool in plain.tools or []]
        planned_names = [tool["function"]["name"] for tool in planned.tools or []]
        self.assertNotIn("tick_checklist_item", plain_names)
        self.assertIn("tick_checklist_item", planned_names)
        self.assertIn("checklist_status", planned_names)
        # Every declared schema still has a handler, or complete() would refuse the turn.
        self.assertEqual(set(planned.handlers or {}), set(planned_names))
        self.assertEqual(CHECKLIST_TOOL["function"]["name"], "tick_checklist_item")
        # The bound tool needs no path: the state file is fixed by the wiring.
        self.assertNotIn("path", CHECKLIST_TOOL["function"]["parameters"]["properties"])

    def test_plan_records_cannot_be_rewritten(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir),
            state_target="plans/p.state.md",
            protected_paths=("plans/p.md", "plans/p.state.md"),
        )
        handlers = agent.handlers or {}

        with self.assertRaises(ValueError) as raised:
            handlers["write_file"](path="plans/p.md", content="wipe")
        self.assertIn("tick_checklist_item", str(raised.exception))
        with self.assertRaises(ValueError):
            handlers["write_file"](path="./plans/p.state.md", content="wipe")
        with self.assertRaises(ValueError):
            handlers["edit_file"](
                path="plans/p.md", old_string="x", new_string="y"
            )

        # Any other path still works, and the protected files were never created.
        handlers["write_file"](path="plans/other.md", content="ok")
        self.assertTrue((self.agent_dir / "plans" / "other.md").is_file())
        self.assertFalse((self.agent_dir / "plans" / "p.md").exists())

    def test_unprotected_agents_can_write_anything(self) -> None:
        agent = build_agent(_settings(llm_agent_dir=self.agent_dir))

        (agent.handlers or {})["write_file"](path="plans/p.md", content="ok")

        self.assertTrue((self.agent_dir / "plans" / "p.md").is_file())

    def test_budgets_and_sampling_are_forwarded(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                max_agent_loop=5,
                max_tool_calls_per_loop=9,
                llm_agent_max_seconds=1.5,
                default_temperature=0.2,
            )
        )
        self.assertEqual(
            agent.model_kwargs,
            {
                "max_agent_loop": 5,
                "max_tool_calls_per_loop": 9,
                "max_seconds": 1.5,
                "temperature": 0.2,
                "max_tokens": None,
            },
        )

    def test_optional_budget_and_temperature_are_omitted(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                max_agent_loop=200,
                max_tool_calls_per_loop=25,
            )
        )
        self.assertEqual(
            agent.model_kwargs,
            {
                "max_agent_loop": 200,
                "max_tool_calls_per_loop": 25,
                "max_tokens": None,
            },
        )

    def test_instructions_default_and_override(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_access_mode="limited")
        )
        self.assertTrue(agent.instructions.startswith(DEFAULT_INSTRUCTIONS))
        self.assertIn(run_agent.EXECUTOR_TOOL_INSTRUCTIONS["read_file"], agent.instructions)
        self.assertNotIn(
            run_agent.EXECUTOR_TOOL_INSTRUCTIONS["browser_explore"], agent.instructions
        )
        override = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_access_mode="limited",
                llm_agent_instructions="Be terse",
            ),
        )
        self.assertTrue(override.instructions.startswith("Be terse"))
        self.assertNotIn(DEFAULT_INSTRUCTIONS, override.instructions)
        self.assertIn(
            run_agent.EXECUTOR_TOOL_INSTRUCTIONS["read_file"], override.instructions
        )

    def test_configured_root_is_used_by_file_handlers(self) -> None:
        agent = build_agent(_settings(llm_agent_dir=self.agent_dir))
        self.assertIsNotNone(agent.handlers)
        agent.handlers["write_file"](path="hello.txt", content="hi")
        self.assertEqual((self.agent_dir / "hello.txt").read_text(encoding="utf-8"), "hi")

    def test_disabled_tools_do_not_create_root(self) -> None:
        unused_root = Path(self._tmp.name) / "unused"
        agent = build_agent(_settings(llm_agent_dir=unused_root, llm_agent_tools=False))
        self.assertIsNone(agent.tools)
        self.assertIsNone(agent.handlers)
        self.assertFalse(unused_root.exists())

    def test_deny_removes_tools_from_the_executor(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                web_fetch_url="http://crawler.test/fetch",
                llm_agent_tool_deny="exec_command, web_fetch",
            )
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("exec_command", names)
        self.assertNotIn("web_fetch", names)
        self.assertIn("read_file", names)
        # The handler map still matches the schemas the model can see.
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_only_keeps_exactly_the_listed_tools(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_tool_only=" read_file , write_file ")
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, ["read_file", "write_file"])
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_a_memory_store_brings_its_tools(self) -> None:
        store = MemoryStore(PathSandbox(self.agent_dir), "memory")
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_tool_disabled=""),
            memory_store=store,
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertIn("task_working_notes", names)
        self.assertIn("investigate", names)
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_a_global_memory_store_brings_its_tools(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir), global_memory=mock.Mock()
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertIn("global_memory_remember", names)
        self.assertIn("global_memory_recall", names)
        self.assertEqual(set(agent.handlers or {}), set(names))
        self.assertIn("global_memory_recall", agent.instructions)

    def test_durable_memory_is_recalled_into_the_executor_instructions(self) -> None:
        store = _FakeGlobalMemory(
            [{"id": "r1", "kind": "preference", "content": "User prefers concise answers"}]
        )
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir),
            global_memory=store,
            goal="migrate the database",
        )

        self.assertEqual(store.queries, ["migrate the database"])
        self.assertIn("UNVERIFIED", agent.instructions)
        self.assertIn("User prefers concise answers (id=r1)", agent.instructions)
        # The recalled block sits after the tool prompts.
        self.assertLess(
            agent.instructions.index(run_agent.GLOBAL_MEMORY_INSTRUCTIONS),
            agent.instructions.index("UNVERIFIED"),
        )

    def test_goal_less_run_recalls_profile_facts_with_the_fallback_query(self) -> None:
        store = _FakeGlobalMemory([])
        build_agent(_settings(llm_agent_dir=self.agent_dir), global_memory=store)

        self.assertEqual(store.queries, [MEMORY_FALLBACK_QUERY])

    def test_empty_recall_adds_no_memory_block(self) -> None:
        store = _FakeGlobalMemory([])
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir), global_memory=store, goal="anything"
        )

        self.assertEqual(len(store.queries), 1)
        self.assertNotIn("UNVERIFIED", agent.instructions)

    def test_long_goal_is_truncated_for_the_recall_query(self) -> None:
        store = _FakeGlobalMemory([])
        build_agent(
            _settings(llm_agent_dir=self.agent_dir),
            global_memory=store,
            goal="x" * (MEMORY_QUERY_MAX_CHARS + 500),
        )

        self.assertEqual(store.queries, ["x" * MEMORY_QUERY_MAX_CHARS])

    def test_auto_recall_can_be_disabled(self) -> None:
        store = _FakeGlobalMemory(
            [{"id": "r1", "kind": "preference", "content": "User prefers concise answers"}]
        )
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_global_memory_auto_recall=False,
            ),
            global_memory=store,
            goal="migrate the database",
        )

        self.assertEqual(store.queries, [])
        self.assertNotIn("User prefers concise answers", agent.instructions)

    def test_auto_recall_respects_tool_policy(self) -> None:
        for option in ("llm_agent_tool_deny", "llm_agent_tool_disabled"):
            with self.subTest(option=option):
                store = _FakeGlobalMemory(
                    [
                        {
                            "id": "r1",
                            "kind": "preference",
                            "content": "User prefers concise answers",
                        }
                    ]
                )
                agent = build_agent(
                    _settings(
                        llm_agent_dir=self.agent_dir,
                        **{option: "global_memory_recall"},
                    ),
                    global_memory=store,
                    goal="migrate the database",
                )

                self.assertEqual(store.queries, [])
                self.assertNotIn("User prefers concise answers", agent.instructions)

    def test_recall_failure_is_logged_and_never_fails_the_build(self) -> None:
        store = _FakeGlobalMemory(error=RuntimeError("chroma down"))
        with self.assertLogs("agent.run", level="WARNING") as logs:
            agent = build_agent(
                _settings(llm_agent_dir=self.agent_dir),
                global_memory=store,
                goal="migrate the database",
            )

        self.assertNotIn("UNVERIFIED", agent.instructions)
        self.assertTrue(any("auto-recall failed" in line for line in logs.output))

    def test_subagents_do_not_get_global_memory(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir)
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
        toolset = run_agent.build_toolset(
            settings,
            file_tools,
            evidence,
            global_memory=mock.Mock(),
            with_exec=False,
        )

        self.assertNotIn("global_memory_remember", toolset.names)
        self.assertNotIn("global_memory_recall", toolset.names)

    def test_deny_wins_over_only(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_tool_only="read_file,write_file",
                llm_agent_tool_deny="write_file",
            )
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, ["read_file"])

    def test_denying_every_tool_leaves_a_plain_chat_agent(self) -> None:
        blocked = (
            "exec_command,task_working_notes,investigate,get_time,web_search,web_fetch,"
            "browser_fetch,list_files,search_names,search_content,read_file,write_file,"
            "edit_file,create_directory,delete_path,move_path,describe_image,"
            "global_memory_remember,global_memory_recall"
        )
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_access_mode="limited",
                llm_agent_tool_deny=blocked,
            )
        )

        self.assertIsNone(agent.tools)
        self.assertIsNone(agent.handlers)
        # No tool is offered, so no tool fragment reaches the system prompt either.
        self.assertEqual(agent.instructions, DEFAULT_INSTRUCTIONS)

    def test_disabled_global_memory_removes_tools_and_prompt(self) -> None:
        agent = build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_tool_disabled="global_memory_recall,global_memory_remember",
            ),
            global_memory=mock.Mock(),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("global_memory_remember", names)
        self.assertNotIn("global_memory_recall", names)
        self.assertNotIn(run_agent.GLOBAL_MEMORY_INSTRUCTIONS, agent.instructions)

    def test_disabled_global_memory_is_not_opened(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_tool_disabled="global_memory_recall,global_memory_remember",
        )

        with mock.patch.object(run_agent.GlobalMemory, "from_settings") as open_store:
            store = run_agent._global_memory(settings)

        self.assertIsNone(store)
        open_store.assert_not_called()

    def test_cli_flags_parse_through_settings(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=[
                    "--llm-agent-goal",
                    "do it",
                    "--llm-agent-tools",
                    "false",
                    "--max-agent-loop",
                    "3",
                ],
                _env_file=None,
                api_key="none",
            )
        self.assertEqual(settings.llm_agent_goal, "do it")
        self.assertFalse(settings.llm_agent_tools)
        self.assertEqual(settings.max_agent_loop, 3)

    def test_verbose_loop_flag_parses(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=["--llm-agent-verbose-loop", "true"],
                _env_file=None,
                api_key="none",
            )
        self.assertTrue(settings.llm_agent_verbose_loop)


class SkillsWiringTests(unittest.TestCase):
    """The skills library wiring: executor tools, the author guard and the gate."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _store(self) -> SkillStore:
        return SkillStore(self.agent_dir / "skills", embedding_function=_FakeSkillEmbeddings())

    def test_a_skills_store_brings_its_tools(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_skills=True),
            skills=self._store(),
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertIn("skills", names)
        self.assertIn("save_skill", names)
        self.assertEqual(set(agent.handlers or {}), set(names))
        self.assertIn(SKILLS_INSTRUCTIONS, agent.instructions)
        self.assertIn(SAVE_SKILL_DELEGATION_INSTRUCTIONS, agent.instructions)

    def test_creation_off_drops_save_skill_and_its_prompt(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_skills=True, llm_agent_skill_creation="off"),
            skills=self._store(),
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertIn("skills", names)
        self.assertNotIn("save_skill", names)
        self.assertNotIn(SAVE_SKILL_DELEGATION_INSTRUCTIONS, agent.instructions)
        self.assertIn(SKILLS_INSTRUCTIONS, agent.instructions)

    def test_with_skill_creation_false_drops_save_skill_and_its_mention(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_skills=True),
            skills=self._store(),
            with_skill_creation=False,
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertIn("skills", names)
        self.assertNotIn("save_skill", names)
        self.assertNotIn(SAVE_SKILL_DELEGATION_INSTRUCTIONS, agent.instructions)
        self.assertIn(SKILLS_INSTRUCTIONS, agent.instructions)
        skills_schema = next(
            tool for tool in agent.tools or [] if tool["function"]["name"] == "skills"
        )
        self.assertNotIn("save_skill", skills_schema["function"]["description"])

    def test_subagents_do_not_get_save_skill(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_skills=True)
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
        toolset = run_agent.build_toolset(
            settings,
            file_tools,
            evidence,
            skills=self._store(),
            with_exec=False,
        )

        self.assertIn("skills", toolset.names)
        self.assertNotIn("save_skill", toolset.names)

    def test_skills_are_on_by_default(self) -> None:
        store = run_agent._skills(_settings(llm_agent_dir=self.agent_dir))

        self.assertIsInstance(store, SkillStore)

    def test_skills_can_be_switched_off(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_skills=False)

        self.assertIsNone(run_agent._skills(settings))

    def test_disabled_skills_is_not_opened(self) -> None:
        settings = _settings(llm_agent_skills=True, llm_agent_tool_disabled="skills,save_skill")

        with mock.patch.object(SkillStore, "from_settings") as open_store:
            store = run_agent._skills(settings)

        self.assertIsNone(store)
        open_store.assert_not_called()

    def test_the_author_runner_refreshes_the_store(self) -> None:
        store = self._store()
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_skills=True)
        runner = run_agent._skill_author(settings, store)

        def fake_send(prompt: str) -> RunResult:
            skill_dir = store.path / "fresh-skill"
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(
                "---\nname: fresh-skill\ndescription: Written by the author.\n---\nbody\n",
                encoding="utf-8",
            )
            return RunResult(text="done", status=RunStatus.COMPLETED)

        with mock.patch.object(run_agent, "ChatSession") as session_cls:
            session_cls.return_value.send.side_effect = fake_send
            runner("author it")

        self.assertEqual([item["name"] for item in store.list_skills()["skills"]], ["fresh-skill"])


class _FakeSkillEmbeddings(EmbeddingFunction):
    """Deterministic word-hash embeddings so the wiring tests stay offline."""

    def __init__(self) -> None:
        pass

    def __call__(self, input):  # noqa: A002 - Chroma's protocol name
        vectors = []
        for text in input:
            vector = [0.0] * 16
            for word in str(text).lower().split():
                digest = hashlib.md5(word.encode("utf-8")).digest()
                vector[digest[0] % 16] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors

    @staticmethod
    def name() -> str:
        return "test-fake-skills"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config) -> "_FakeSkillEmbeddings":
        return _FakeSkillEmbeddings()


class SubagentPolicyTests(unittest.TestCase):
    """The delegated investigation gets the same builder under a read-only policy."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _agent(self, **overrides: Any):
        settings = _settings(llm_agent_dir=self.agent_dir, **overrides)
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
        return run_agent._investigator_agent(settings, file_tools, evidence)

    def test_subagent_is_read_only_and_has_no_shell(self) -> None:
        agent = self._agent(
            llm_agent_exec_mode="manual",
            web_search_url="http://s/search",
            llm_agent_tool_disabled="",
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(
            names,
            ["get_time", "web_search", "browser_fetch", "list_files", "search_names", "search_content", "read_file"],
        )
        for forbidden in (
            "exec_command",
            "write_file",
            "edit_file",
            "create_directory",
            "delete_path",
            "move_path",
            "task_working_notes",
            "global_memory_remember",
            "global_memory_recall",
            "investigate",
        ):
            self.assertNotIn(forbidden, names)
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_deny_reaches_the_subagent(self) -> None:
        agent = self._agent(
            llm_agent_tool_deny="list_files,read_file", llm_agent_tool_disabled=""
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("list_files", names)
        self.assertNotIn("read_file", names)
        self.assertIn("search_content", names)

    def test_subagent_policy_names_only_real_tools(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            web_search_url="http://s/search",
            web_fetch_url="http://f/fetch",
        )
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
        candidates = run_agent.build_toolset(settings, file_tools, evidence, with_exec=False)

        # A misspelled name in INVESTIGATOR_POLICY would silently shrink the sub-agent.
        self.assertEqual(
            set(investigator.INVESTIGATOR_POLICY.allow or ()) - set(candidates.names), set()
        )

    def test_browser_subagent_gets_browser_and_vision_but_no_writes(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            browser_mcp_command="npx --yes @playwright/mcp@latest --browser chromium",
            llm_agent_browser_auto_describe=False,
        )
        fake = ToolSet.of(
            *[
                ToolSpec.from_schema(
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": "",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    },
                    lambda **kwargs: {},
                )
                for name in (
                    "browser_navigate",
                    "browser_take_screenshot",
                    "browser_file_upload",
                    "browser_drop",
                )
            ]
        )
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
        agent = run_agent._browser_agent(settings, file_tools, evidence, fake)

        names = [tool["function"]["name"] for tool in agent.tools or []]
        for wanted in (
            "browser_navigate",
            "browser_take_screenshot",
            "describe_image",
        ):
            self.assertIn(wanted, names)
        for forbidden in (
            "write_file",
            "edit_file",
            "read_file",
            "list_files",
            "search_names",
            "search_content",
            "browser_fetch",
            "exec_command",
            "browser_file_upload",
            "browser_drop",
        ):
            self.assertNotIn(forbidden, names)

    def test_browser_subagent_auto_describes_and_drops_describe_image(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            browser_mcp_command="npx --yes @playwright/mcp@latest --browser chromium",
        )
        fake = ToolSet.of(
            ToolSpec.from_schema(
                {
                    "type": "function",
                    "function": {
                        "name": "browser_take_screenshot",
                        "description": "",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                lambda **kwargs: {},
            )
        )
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
        agent = run_agent._browser_agent(settings, file_tools, evidence, fake)

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("browser_take_screenshot", names)
        self.assertNotIn("describe_image", names)
        self.assertNotIn("describe_image", agent.instructions)
        self.assertIn("purpose", agent.instructions)

    def test_stale_playwright_artifacts_are_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(
                llm_agent_dir=tmp,
                browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
            )
            stale = Path(tmp) / ".playwright-mcp"
            stale.mkdir()
            (stale / "page-1.png").write_bytes(b"old")
            file_tools = FileTools(settings.llm_agent_dir)
            evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)

            with mock.patch.object(
                run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
            ):
                run_agent._browser_explore_toolset(settings, file_tools, evidence)

            self.assertFalse(stale.exists())


class CommandReviewerWiringTests(unittest.TestCase):
    """The command reviewer is built once per run from the shared workspace."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_the_reviewer_is_built_once_with_the_run_workspace(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir)
        file_tools = FileTools(settings.llm_agent_dir)
        sentinel = object()
        request = {"command": "ls", "purpose": "list"}

        with (
            mock.patch.object(
                run_agent.command_reviewer_agent,
                "build_command_reviewer",
                return_value=sentinel,
            ) as build,
            mock.patch.object(
                run_agent.command_reviewer_agent,
                "review_command",
                return_value={"risk": "SAFE"},
            ) as review,
        ):
            reviewer = run_agent._command_reviewer(settings, "goal", file_tools)
            verdict = reviewer(request)

        self.assertEqual(verdict, {"risk": "SAFE"})
        build.assert_called_once_with(settings, file_tools)
        review.assert_called_once_with(
            sentinel,
            mock.ANY,
            "goal",
            request,
            on_compaction_event=run_agent._print_compaction_event,
            control=None,
        )

    def test_the_exec_tool_is_wired_with_that_reviewer(self) -> None:
        for mode in ("review", "permissive"):
            with self.subTest(mode=mode):
                settings = _settings(
                    llm_agent_dir=self.agent_dir, llm_agent_exec_mode=mode
                )
                file_tools = FileTools(settings.llm_agent_dir)
                evidence = EvidenceSink(
                    file_tools.sandbox, settings.llm_agent_evidence_dir
                )

                with mock.patch.object(
                    run_agent, "_command_reviewer", return_value=lambda request: None
                ) as reviewer:
                    run_agent.build_toolset(settings, file_tools, evidence, goal="goal")

                reviewer.assert_called_once_with(settings, "goal", file_tools, control=None)

    def test_the_full_mode_default_wires_the_reviewer(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_access_mode="full")
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)

        with mock.patch.object(
            run_agent, "_command_reviewer", return_value=lambda request: None
        ) as reviewer:
            run_agent.build_toolset(settings, file_tools, evidence, goal="goal")

        reviewer.assert_called_once_with(settings, "goal", file_tools, control=None)


class WarnExecModeTests(unittest.TestCase):
    """Startup banner: the operator hears when approval is not the gate."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _warn(self, **overrides: Any) -> tuple[str, str]:
        settings = _settings(llm_agent_dir=self.agent_dir, **overrides)
        err = io.StringIO()
        with redirect_stderr(err):
            with self.assertLogs(run_agent.LOGGER, level="INFO") as logs:
                run_agent._warn_exec_mode(settings)
        return err.getvalue(), "\n".join(logs.output)

    def test_permissive_warns_once_on_the_log(self) -> None:
        stderr, logged = self._warn(llm_agent_exec_mode="permissive")

        # Logged, never printed as well: one line on the console, one record in the file.
        self.assertEqual(stderr, "")
        self.assertIn("exec mode='permissive'", logged)
        self.assertIn("no TTY is available", logged)

    def test_dangerous_warns_once_on_the_log(self) -> None:
        stderr, logged = self._warn(llm_agent_exec_mode="dangerous")

        self.assertEqual(stderr, "")
        self.assertIn("exec mode='dangerous'", logged)

    def test_the_default_mode_is_review_and_does_not_warn(self) -> None:
        stderr, logged = self._warn(llm_agent_access_mode="full")

        self.assertEqual(stderr, "")
        self.assertIn("exec mode=review", logged)

    def test_manual_only_reports_the_limits(self) -> None:
        stderr, logged = self._warn(llm_agent_exec_mode="manual")

        self.assertEqual(stderr, "")
        self.assertIn("exec mode=manual timeout=", logged)

    def test_a_disabled_toolset_prints_nothing(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_tools=False)
        err = io.StringIO()
        with redirect_stderr(err):
            run_agent._warn_exec_mode(settings)

        self.assertEqual(err.getvalue(), "")


class BuildSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_verbose_loop_wires_the_progress_printer(self) -> None:
        session = build_session(_settings(llm_agent_dir=self.agent_dir, llm_agent_verbose_loop=True))
        self.assertIs(session.on_loop, run_agent._print_loop)

    def test_verbose_loop_is_off_by_default(self) -> None:
        session = build_session(_settings(llm_agent_dir=self.agent_dir))
        self.assertIsNone(session.on_loop)

    def test_tool_messages_are_always_observed(self) -> None:
        session = build_session(_settings(llm_agent_dir=self.agent_dir))

        # A quiet console still feeds the exec approval prompt the model's own words.
        self.assertIsNotNone(session.on_message)

    def test_explicit_override_wins_over_settings(self) -> None:
        session = build_session(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_verbose_loop=True),
            verbose_loop=False,
        )
        self.assertIsNone(session.on_loop)

    def test_extra_instructions_reach_the_executor_agent(self) -> None:
        session = build_session(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_access_mode="limited"),
            extra_instructions="## Plan\nfollow it",
        )
        self.assertTrue(session.agent.instructions.endswith("## Plan\nfollow it"))
        self.assertIn(DEFAULT_INSTRUCTIONS, session.agent.instructions)

    def test_planner_session_uses_the_planner_model(self) -> None:
        session = run_agent.build_planner_session(
            _settings(
                llm_agent_dir=self.agent_dir,
                model_name="openai/executor",
                llm_agent_planner_model="openai/planner",
            ),
            "plans/p.md",
        )
        self.assertEqual(session.client.model_name, "openai/planner")
        self.assertIn("plans/p.md", session.agent.instructions)

    def test_planner_session_falls_back_to_the_executor_model(self) -> None:
        session = run_agent.build_planner_session(
            _settings(llm_agent_dir=self.agent_dir, model_name="openai/executor"),
            "plans/p.md",
        )
        self.assertEqual(session.client.model_name, "openai/executor")

    def test_planner_session_gets_the_browser_prompt_only_while_offered(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            browser_mcp_command="npx --yes @playwright/mcp@0.0.86 --browser chromium",
        )
        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ):
            session = run_agent.build_planner_session(settings, "plans/p.md")
        self.assertIn(run_agent.BROWSER_DELEGATION_INSTRUCTIONS, session.agent.instructions)

        with mock.patch.object(
            run_agent, "browser_tools", return_value=_browser_toolset("browser_navigate")
        ):
            disabled = run_agent.build_planner_session(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    browser_mcp_command=settings.browser_mcp_command,
                    llm_agent_tool_disabled="browser_explore",
                ),
                "plans/p.md",
            )
        self.assertNotIn(
            run_agent.BROWSER_DELEGATION_INSTRUCTIONS, disabled.agent.instructions
        )

    def test_plan_banner_fields_report_the_planner_model_and_budgets(self) -> None:
        fields = run_agent._plan_fields(
            _settings(
                model_name="openai/executor",
                api_base="http://executor/v1",
                llm_agent_planner_model="openai/planner",
                llm_agent_plan_max_loop=4,
                llm_agent_plan_max_calls=6,
            )
        )
        self.assertEqual(fields["model"], "openai/planner")
        self.assertEqual(fields["api_base"], "http://executor/v1")
        self.assertEqual(fields["max_agent_loop"], 4)
        self.assertEqual(fields["max_tool_calls_per_loop"], 6)

    def test_run_fields_default_to_the_executor_model(self) -> None:
        fields = run_agent._run_fields(_settings(model_name="openai/executor"))
        self.assertEqual(fields["model"], "openai/executor")


class ReportTests(unittest.TestCase):
    def _run(self, **overrides: Any) -> RunResult:
        values: dict[str, Any] = {
            "status": RunStatus.COMPLETED,
            "text": "done",
            "iterations": 3,
            "tool_calls_made": 4,
            "elapsed_ms": 42700.0,
            "usage": {"prompt_tokens": 812, "completion_tokens": 96, "total_tokens": 908},
        }
        values.update(overrides)
        return RunResult(**values)

    def test_report_shows_total_execution_time_and_tokens(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._report(self._run())

        text = out.getvalue()
        self.assertIn("[completed]", text)
        self.assertIn("iterations=3", text)
        self.assertIn("tool_calls=4", text)
        self.assertIn("elapsed=42.7s", text)
        self.assertIn("prompt=812 completion=96 total=908", text)

    def test_the_answer_is_separated_from_the_metrics(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._report(self._run())

        lines = out.getvalue().splitlines()
        self.assertIn("iterations=3", lines[0])
        self.assertEqual(lines[1], "")
        self.assertEqual(lines[2], "done")

    def test_report_marks_missing_timing_as_unknown(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._report(self._run(elapsed_ms=None, usage={}))

        text = out.getvalue()
        self.assertIn("elapsed=?", text)
        # Unknown token counters are omitted rather than rendered as "prompt=?".
        self.assertNotIn("tokens(", text)

    def test_report_includes_stop_reason_and_error(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._report(
                self._run(
                    status=RunStatus.ABORTED,
                    text=None,
                    stop_reason="stagnation",
                    error="stuck",
                )
            )

        text = out.getvalue()
        self.assertIn("[aborted]", text)
        self.assertIn("stop_reason=stagnation", text)
        self.assertIn("error=stuck", text)

    def test_result_fields_mirror_the_report(self) -> None:
        fields = run_agent._result_fields(self._run())
        self.assertEqual(fields["iterations"], 3)
        self.assertEqual(fields["tool_calls"], 4)
        self.assertEqual(fields["elapsed"], "42.7s")
        self.assertEqual(fields["tokens"], "prompt=812 completion=96 total=908")
        self.assertNotIn("stop_reason", fields)


class LoopPrinterTests(unittest.TestCase):
    def _progress(self, **overrides: Any) -> LoopProgress:
        values: dict[str, Any] = {
            "iteration": 3,
            "limit": 200,
            "elapsed_ms": 1800.0,
            "total_elapsed_ms": 5400.0,
            "usage": {"prompt_tokens": 812, "completion_tokens": 96, "total_tokens": 908},
            "cumulative_usage": {"prompt_tokens": 2000, "completion_tokens": 300, "total_tokens": 2300},
            "tool_names": ["write_file"],
            "text": "Creating the report now.",
        }
        values.update(overrides)
        return LoopProgress(**values)

    def test_header_shows_loop_metrics_without_repeating_the_message(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._print_loop(self._progress())

        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "── loop 3/200 ── 1.8s (total 5.4s)")
        self.assertEqual(
            lines[1], "   908 tokens (812 in / 96 out) ── tools: write_file"
        )
        # The message is printed earlier, before its tools run.
        self.assertNotIn("Creating the report now.", out.getvalue())
        self.assertEqual(lines[2], "")

    def test_a_silent_tool_turn_says_so(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._print_loop(self._progress(text=None))

        lines = out.getvalue().splitlines()
        self.assertEqual(lines[2], "   (no message — the model only called a tool)")

    def test_a_compaction_start_event_is_printed(self) -> None:
        event = Compaction(
            before=95_068,
            after=None,
            source="provider",
            limit=136_000,
            ratio=0.70,
            phase="start",
            messages_before=48,
        )
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._print_compaction_event(event)

        text = out.getvalue()
        self.assertIn("context compaction started", text)
        self.assertIn("95068", text)
        self.assertIn("messages=48", text)

    def test_a_compaction_finish_event_reports_the_duration(self) -> None:
        event = Compaction(
            before=95_068,
            after=14_892,
            source="provider",
            limit=136_000,
            ratio=0.70,
            elapsed_ms=612_400.0,
        )
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._print_compaction_event(event)

        text = out.getvalue()
        self.assertIn("context compacted in 10m12.4s", text)
        self.assertIn("95068", text)
        self.assertIn("~14892", text)

    def test_a_no_shrink_compaction_says_so(self) -> None:
        event = Compaction(
            before=5_076,
            after=5_076,
            source="estimate",
            limit=8_000,
            ratio=0.50,
            elapsed_ms=900.0,
            applied=False,
        )
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._print_compaction_event(event)

        text = out.getvalue()
        self.assertIn("did not shrink", text)
        self.assertNotIn("context compacted", text)

    def test_the_loop_header_no_longer_repeats_the_compaction(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._print_loop(
                self._progress(
                    compaction=Compaction(
                        before=95_068,
                        after=14_892,
                        source="provider",
                        limit=136_000,
                        ratio=0.70,
                    )
                )
            )

        self.assertNotIn("context compacted", out.getvalue())

    def test_the_observer_prints_the_message_indented(self) -> None:
        narration = run_agent._Narration()
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._message_observer(True, narration)("first\nsecond", ["write_file"])

        self.assertEqual(out.getvalue().splitlines(), ["   first", "   second", ""])
        self.assertEqual(narration.read(), "first\nsecond")

    def test_the_observer_records_the_message_on_a_quiet_console(self) -> None:
        narration = run_agent._Narration()
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._message_observer(False, narration)("Running the solver.", ["exec_command"])

        self.assertEqual(out.getvalue(), "")
        self.assertEqual(narration.read(), "Running the solver.")

    def test_an_empty_message_clears_the_previous_one(self) -> None:
        narration = run_agent._Narration()
        observer = run_agent._message_observer(True, narration)
        with redirect_stdout(io.StringIO()):
            observer("first", ["read_file"])

        out = io.StringIO()
        with redirect_stdout(out):
            observer("", ["exec_command"])

        self.assertEqual(out.getvalue(), "")
        self.assertEqual(narration.read(), "")

    def test_final_turn_does_not_repeat_the_answer(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            run_agent._print_loop(
                self._progress(tool_names=[], text="5°C in Quebec City.")
            )

        lines = out.getvalue().splitlines()
        self.assertIn("tools: none", lines[1])
        # The report prints the answer once; the loop block must not duplicate it.
        self.assertNotIn("Quebec City", out.getvalue())


class PlanPhaseTests(unittest.TestCase):
    """The planning phase end to end, with only the model call faked."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _settings(self, **overrides: Any) -> Settings:
        return _settings(llm_agent_dir=self.agent_dir, **overrides)

    def _session(
        self,
        *,
        file_text: str | None = None,
        answer: str | None = None,
        status: RunStatus = RunStatus.COMPLETED,
    ) -> Any:
        session = mock.Mock()

        def send(text: str) -> RunResult:
            if status is RunStatus.COMPLETED and file_text is not None:
                path = self.agent_dir / session.plan_target
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(file_text, encoding="utf-8")
            return RunResult(status=status, text=answer, elapsed_ms=1200.0)

        session.send.side_effect = send
        return session

    def _patched(self, session: Any) -> Any:
        def build(settings: Settings, plan_target: str, **_kwargs: Any) -> Any:
            session.plan_target = plan_target
            return session

        return mock.patch.object(run_agent, "build_planner_session", side_effect=build)

    def test_plan_phase_uses_the_file_the_planner_wrote(self) -> None:
        session = self._session(
            file_text="# Plan\n\n## Steps\n1. go\n",
            answer="summary the file does not need",
        )
        with self._patched(session), redirect_stdout(io.StringIO()) as out:
            run, plan = run_agent._plan_phase(self._settings(), "do the thing", report_text=False)

        self.assertEqual(run.status, RunStatus.COMPLETED)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(plan.path.startswith("plans/plan-"))
        self.assertTrue(plan.path.endswith("-do-the-thing.md"))
        self.assertEqual(plan.text, "# Plan\n\n## Steps\n1. go\n")
        self.assertIn(f"plan saved to {plan.path}", out.getvalue())

    def test_plan_phase_frames_the_goal_for_the_planner(self) -> None:
        session = self._session(file_text="# Plan\n", answer="# Plan\n")
        with self._patched(session), redirect_stdout(io.StringIO()):
            _, plan = run_agent._plan_phase(self._settings(), "do the thing", report_text=False)

        assert plan is not None
        sent = session.send.call_args.args[0]
        self.assertTrue(sent.startswith(planner.PLANNER_PROMPT_PREAMBLE))
        self.assertIn("do the thing", sent)
        # The file is still named from the raw goal, never from the framing text.
        self.assertTrue(plan.path.endswith("-do-the-thing.md"))

    def test_plan_phase_falls_back_to_the_answer_when_the_file_is_missing(self) -> None:
        session = self._session(file_text=None, answer="## Goal\n\nship it")
        with self._patched(session), self.assertLogs("agents.planner", level="WARNING"):
            with redirect_stdout(io.StringIO()):
                _, plan = run_agent._plan_phase(self._settings(), "goal", report_text=False)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.text, "## Goal\n\nship it")
        # The answer is persisted so the executor can still tick the checklist.
        self.assertTrue((self.agent_dir / plan.path).is_file())

    def test_plan_phase_reports_failure_without_a_plan(self) -> None:
        session = self._session(file_text="# Plan\n", status=RunStatus.FAILED)
        with self._patched(session), redirect_stdout(io.StringIO()) as out:
            with self.assertLogs(run_agent.LOGGER, level="WARNING") as logs:
                run, plan = run_agent._plan_phase(self._settings(), "goal", report_text=False)

        self.assertEqual(run.status, RunStatus.FAILED)
        self.assertIsNone(plan)
        # One warning on the log; nothing repeated on stdout for the same event.
        self.assertTrue(
            any("continuing without a plan" in line for line in logs.output)
        )
        self.assertNotIn("continuing without a plan", out.getvalue())
        self.assertFalse((self.agent_dir / "plans").exists())

    def test_plan_phase_can_print_the_plan_text(self) -> None:
        session = self._session(file_text="# Plan\n", answer="# Plan\n")
        with self._patched(session), redirect_stdout(io.StringIO()) as out:
            _, plan = run_agent._plan_phase(self._settings(), "goal", report_text=True)

        self.assertIsNotNone(plan)
        self.assertIn("# Plan", out.getvalue())

    def test_plan_phase_refines_a_draft_with_answers(self) -> None:
        session = self._session(file_text="# refined\n", answer="# refined\n")
        base = planner.Plan(path="plans/p.md", text="# draft", state="plans/p.state.md")
        answers = [planner.PlanAnswer("q", "JSON", "option", True)]

        with self._patched(session), redirect_stdout(io.StringIO()):
            _, plan = run_agent._plan_phase(
                self._settings(),
                "goal",
                report_text=False,
                target=base.path,
                base=base,
                answers=answers,
            )

        sent = session.send.call_args.args[0]
        self.assertIn("User decisions", sent)
        self.assertIn("JSON", sent)
        self.assertIn("# draft", sent)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.text, "# refined\n")

    def test_plan_phase_tags_the_planner_journal_entries(self) -> None:
        session = self._session(file_text="# Plan\n", answer="# Plan\n")
        captured: list[dict[str, Any]] = []

        def build(settings: Settings, plan_target: str, **kwargs: Any) -> Any:
            session.plan_target = plan_target
            kwargs["journal"]({"role": "assistant", "content": "planning"})
            kwargs["journal"](
                {"role": "user", "content": "guard", "meta": {"kind": "notice"}}
            )
            return session

        with mock.patch.object(run_agent, "build_planner_session", side_effect=build), \
                redirect_stdout(io.StringIO()):
            run_agent._plan_phase(
                self._settings(), "goal", report_text=False, journal=captured.append
            )

        # Every planner turn is tagged as a plan entry; an existing kind survives.
        self.assertEqual(captured[0]["meta"]["kind"], "plan")
        self.assertEqual(captured[0]["meta"]["attempt"], "draft")
        self.assertEqual(captured[1]["meta"]["kind"], "notice")
        # The planner's final answer (its plan) is mirrored as a tagged entry too.
        self.assertEqual(captured[-1]["content"], "# Plan\n")
        self.assertEqual(captured[-1]["meta"]["kind"], "plan")
        self.assertEqual(captured[-1]["meta"]["attempt"], "draft")
        self.assertIs(captured[-1]["meta"]["final"], True)

    def test_plan_phase_names_refine_and_revise_attempts(self) -> None:
        base = planner.Plan(path="plans/p.md", text="# base", state="plans/p.state.md")
        revise_captured: list[dict[str, Any]] = []
        session = self._session(file_text="# revised\n", answer="# revised\n")
        with self._patched(session), redirect_stdout(io.StringIO()):
            run_agent._plan_phase(
                self._settings(),
                "goal",
                report_text=False,
                target=base.path,
                base=base,
                journal=revise_captured.append,
            )
        self.assertEqual(revise_captured[-1]["meta"]["attempt"], "revise")

        refine_captured: list[dict[str, Any]] = []
        answers = [planner.PlanAnswer("q", "JSON", "option", True)]
        session = self._session(file_text="# refined\n", answer="# refined\n")
        with self._patched(session), redirect_stdout(io.StringIO()):
            run_agent._plan_phase(
                self._settings(),
                "goal",
                report_text=False,
                target=base.path,
                base=base,
                answers=answers,
                journal=refine_captured.append,
            )
        self.assertEqual(refine_captured[-1]["meta"]["attempt"], "refine")

    def test_plan_status_comes_from_the_state_file(self) -> None:
        path = self.agent_dir / "plans" / "p.state.md"
        path.parent.mkdir(parents=True)
        path.write_text("- [x] a\n- [ ] b\n", encoding="utf-8")
        out = io.StringIO()

        with redirect_stdout(out):
            run_agent._report_plan_status(
                self._settings(),
                planner.Plan(path="plans/p.md", text="", state="plans/p.state.md"),
            )

        self.assertEqual(
            out.getvalue().strip(),
            "plan status: 1/2 steps ticked (plans/p.state.md)",
        )

    def test_plan_status_is_silent_without_a_state_file(self) -> None:
        out = io.StringIO()

        with redirect_stdout(out):
            run_agent._report_plan_status(
                self._settings(), planner.Plan(path="plans/p.md", text="")
            )

        self.assertEqual(out.getvalue(), "")


class CollectAnswersTests(unittest.TestCase):
    def _questions(self) -> list[planner.PlanQuestion]:
        return [
            planner.PlanQuestion(
                question="Which format?",
                options=(
                    planner.PlanOption("Markdown", True),
                    planner.PlanOption("JSON"),
                ),
            )
        ]

    def test_blank_accepts_the_recommended_option(self) -> None:
        with redirect_stdout(io.StringIO()):
            answers = run_agent._collect_answers(self._questions(), input_fn=lambda _: "")

        self.assertEqual(len(answers), 1)
        self.assertEqual(answers[0].answer, "Markdown")
        self.assertEqual(answers[0].source, "recommended")
        self.assertFalse(answers[0].changed)

    def test_a_number_selects_that_option_and_marks_a_change(self) -> None:
        with redirect_stdout(io.StringIO()):
            answers = run_agent._collect_answers(self._questions(), input_fn=lambda _: "2")

        self.assertEqual(answers[0].answer, "JSON")
        self.assertEqual(answers[0].source, "option")
        self.assertTrue(answers[0].changed)

    def test_equals_prefix_is_a_custom_answer(self) -> None:
        with redirect_stdout(io.StringIO()):
            answers = run_agent._collect_answers(self._questions(), input_fn=lambda _: "=YAML")

        self.assertEqual(answers[0].answer, "YAML")
        self.assertEqual(answers[0].source, "custom")
        self.assertTrue(answers[0].changed)

    def test_free_text_is_a_custom_answer(self) -> None:
        with redirect_stdout(io.StringIO()):
            answers = run_agent._collect_answers(self._questions(), input_fn=lambda _: "YAML")

        self.assertEqual(answers[0].answer, "YAML")
        self.assertTrue(answers[0].changed)

    def test_eof_keeps_the_answers_already_given(self) -> None:
        questions = self._questions() * 2
        values = iter(["", EOFError()])

        def fake_input(_: str) -> str:
            value = next(values)
            if isinstance(value, EOFError):
                raise value
            return value

        with redirect_stdout(io.StringIO()):
            answers = run_agent._collect_answers(questions, input_fn=fake_input)

        self.assertEqual(len(answers), 1)

    def test_a_timed_out_question_takes_the_recommended_option(self) -> None:
        def timed_out(_: str) -> str:
            raise TimeoutError

        out = io.StringIO()
        with self.assertLogs("agent.run", level="WARNING") as logs, redirect_stdout(out):
            answers = run_agent._collect_answers(
                self._questions(), timeout=30, input_fn=timed_out
            )

        self.assertEqual(len(answers), 1)
        self.assertEqual(answers[0].answer, "Markdown")
        self.assertEqual(answers[0].source, "recommended")
        self.assertFalse(answers[0].changed)
        self.assertIn("within 30s", "\n".join(logs.output))
        self.assertIn("Times out in 30s", out.getvalue())

    def test_a_timed_out_question_is_followed_by_the_next_one(self) -> None:
        values = iter([TimeoutError(), "2"])

        def fake_input(_: str) -> str:
            value = next(values)
            if isinstance(value, Exception):
                raise value
            return value

        with redirect_stdout(io.StringIO()):
            answers = run_agent._collect_answers(
                self._questions() * 2, timeout=30, input_fn=fake_input
            )

        self.assertEqual([answer.answer for answer in answers], ["Markdown", "JSON"])
        self.assertEqual(answers[0].source, "recommended")
        self.assertEqual(answers[1].source, "option")

    def test_back_returns_to_the_previous_question_with_its_answer_kept(self) -> None:
        questions = self._questions() * 2
        questions[1] = planner.PlanQuestion(
            question="Which target?",
            options=(planner.PlanOption("README", True), planner.PlanOption("WELCOME")),
        )
        values = iter(["2", "b", "1", "2"])
        out = io.StringIO()

        with redirect_stdout(out):
            answers = run_agent._collect_answers(questions, input_fn=lambda _: next(values))

        # Q1 picks option 2; Q2 goes Back to Q1 which shows its current answer and
        # accepts option 1; Next returns to Q2 and keeps the pending WELCOME choice.
        self.assertEqual([answer.answer for answer in answers], ["Markdown", "WELCOME"])
        self.assertIn("current answer: JSON", out.getvalue())
        self.assertIn("back to the previous question.", out.getvalue())

    def test_back_at_the_first_question_stays_put(self) -> None:
        values = iter(["back", ""])
        out = io.StringIO()
        with redirect_stdout(out):
            answers = run_agent._collect_answers(
                self._questions(), input_fn=lambda _: next(values)
            )
        self.assertEqual(answers[0].answer, "Markdown")
        self.assertIn("no previous question.", out.getvalue())

    def test_the_reader_blocks_when_the_timeout_is_disabled(self) -> None:
        self.assertIs(run_agent._prompt_reader(0), input)

    def test_the_reader_blocks_when_stdin_cannot_be_polled(self) -> None:
        with mock.patch.object(run_agent.prompt_io, "can_time_out", return_value=False):
            self.assertIs(run_agent._prompt_reader(30), input)

    def test_the_reader_reports_a_timeout_and_end_of_stream(self) -> None:
        with mock.patch.object(run_agent.prompt_io, "can_time_out", return_value=True), \
                redirect_stdout(io.StringIO()):
            read = run_agent._prompt_reader(30)
            with mock.patch.object(run_agent.prompt_io, "read_line", return_value=None):
                with self.assertRaises(TimeoutError):
                    read("> ")
            with mock.patch.object(run_agent.prompt_io, "read_line", return_value=""):
                with self.assertRaises(EOFError):
                    read("> ")

    def test_the_reader_returns_the_line_without_its_newline(self) -> None:
        with mock.patch.object(run_agent.prompt_io, "can_time_out", return_value=True), \
                mock.patch.object(
                    run_agent.prompt_io, "read_line", return_value="=YAML\n"
                ), redirect_stdout(io.StringIO()):
            read = run_agent._prompt_reader(30)
            self.assertEqual(read("> "), "=YAML")


class InteractivePlanRefinementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.goal = "build it"
        self.draft = planner.Plan(path="plans/p.md", text="# draft")

    def _question(self) -> planner.PlanQuestion:
        return planner.PlanQuestion(
            question="Which format?",
            options=(planner.PlanOption("Markdown", True), planner.PlanOption("JSON")),
        )

    def _changed(self) -> planner.PlanAnswer:
        return planner.PlanAnswer(
            question="Which format?", answer="JSON", source="option", changed=True
        )

    def test_non_tty_skips_the_questionnaire(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = False
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(run_agent, "_generate_plan_questions") as generate, \
                self.assertLogs("agent.run", level="INFO") as logs, \
                redirect_stderr(io.StringIO()):
            result = run_agent._interactive_plan_refinement(
                _settings(), self.goal, self.draft
            )

        self.assertIsNone(result)
        generate.assert_not_called()
        self.assertIn("not a TTY", "\n".join(logs.output))

    def test_no_questions_keep_the_draft_without_a_replan(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(run_agent, "_generate_plan_questions", return_value=[]), \
                mock.patch.object(run_agent, "_plan_phase") as phase:
            result = run_agent._interactive_plan_refinement(
                _settings(), self.goal, self.draft
            )

        self.assertIsNone(result)
        phase.assert_not_called()

    def test_all_recommended_answers_still_replan(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        answer = planner.PlanAnswer(
            question="Which format?", answer="Markdown", source="recommended", changed=False
        )
        refined = planner.Plan(path=self.draft.path, text="# refined")
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(
                    run_agent, "_generate_plan_questions", return_value=[self._question()]
                ), \
                mock.patch.object(run_agent, "_collect_answers", return_value=[answer]), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(mock.Mock(), refined)
                ) as phase:
            result = run_agent._interactive_plan_refinement(
                _settings(), self.goal, self.draft
            )

        self.assertIs(result, refined)
        phase.assert_called_once()
        self.assertEqual(phase.call_args.kwargs["answers"], [answer])

    def test_the_configured_timeout_reaches_the_questionnaire(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(
                    run_agent, "_generate_plan_questions", return_value=[self._question()]
                ), \
                mock.patch.object(
                    run_agent, "_collect_answers", return_value=[]
                ) as collect:
            run_agent._interactive_plan_refinement(
                _settings(llm_agent_plan_answer_timeout=45), self.goal, self.draft
            )

        self.assertEqual(collect.call_args.kwargs["timeout"], 45)

    def test_no_answers_keep_the_draft(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(
                    run_agent, "_generate_plan_questions", return_value=[self._question()]
                ), \
                mock.patch.object(run_agent, "_collect_answers", return_value=[]), \
                mock.patch.object(run_agent, "_plan_phase") as phase:
            result = run_agent._interactive_plan_refinement(
                _settings(), self.goal, self.draft
            )

        self.assertIsNone(result)
        phase.assert_not_called()

    def test_a_changed_answer_replans_the_same_file(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        refined = planner.Plan(path=self.draft.path, text="# refined")
        answer = self._changed()
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(
                    run_agent, "_generate_plan_questions", return_value=[self._question()]
                ), \
                mock.patch.object(run_agent, "_collect_answers", return_value=[answer]), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(mock.Mock(), refined)
                ) as phase:
            result = run_agent._interactive_plan_refinement(
                _settings(), self.goal, self.draft
            )

        self.assertIs(result, refined)
        self.assertEqual(phase.call_args.kwargs["target"], self.draft.path)
        self.assertEqual(phase.call_args.kwargs["base"], self.draft)
        self.assertEqual(phase.call_args.kwargs["answers"], [answer])

    def test_a_failed_replan_keeps_the_draft(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(
                    run_agent, "_generate_plan_questions", return_value=[self._question()]
                ), \
                mock.patch.object(
                    run_agent, "_collect_answers", return_value=[self._changed()]
                ), \
                mock.patch.object(run_agent, "_plan_phase", return_value=(None, None)), \
                self.assertLogs("agent.run", level="WARNING"), \
                redirect_stderr(io.StringIO()):
            result = run_agent._interactive_plan_refinement(
                _settings(), self.goal, self.draft
            )

        self.assertIsNone(result)

    def test_generation_failure_keeps_the_draft(self) -> None:
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with mock.patch("sys.stdin", stdin), \
                mock.patch.object(
                    run_agent,
                    "_generate_plan_questions",
                    side_effect=ValueError("bad json"),
                ), \
                self.assertLogs("agent.run", level="WARNING"), \
                redirect_stderr(io.StringIO()):
            result = run_agent._interactive_plan_refinement(
                _settings(), self.goal, self.draft
            )

        self.assertIsNone(result)

    def test_generate_questions_uses_json_mode(self) -> None:
        client = mock.Mock()
        client.complete.return_value = mock.Mock(text='{"questions":[]}')
        with mock.patch.object(run_agent, "LLMClient", return_value=client):
            questions = run_agent._generate_plan_questions(
                _settings(), self.goal, self.draft
            )

        self.assertEqual(questions, [])
        self.assertEqual(
            client.complete.call_args.kwargs["response_format"], {"type": "json_object"}
        )


class PlanSummaryTests(unittest.TestCase):
    def _plan(self) -> planner.Plan:
        return planner.Plan(
            path=".task/plans/plan-x.md",
            text="## Goal\n\nShip it.\n\n## Steps\n1. one\n2. two\n",
        )

    def test_generate_plan_summary_asks_the_planner_model_with_context(self) -> None:
        settings = _settings()
        plan = self._plan()
        client = mock.Mock()
        client.complete.return_value = mock.Mock(
            text="```markdown\n**Summary** covering every step.\n```"
        )

        with mock.patch.object(run_agent, "LLMClient", return_value=client) as client_cls:
            summary = run_agent._generate_plan_summary(
                settings,
                "ship the welcome note",
                plan,
                revised=True,
                history="[user] earlier discussion",
                previous_plan="# Old plan\n\n## Steps\n1. old\n",
            )

        self.assertEqual(summary, "**Summary** covering every step.")
        client_cls.assert_called_once()
        client.complete.assert_called_once()
        kwargs = client.complete.call_args.kwargs
        self.assertNotIn("tools", kwargs)
        self.assertNotIn("response_format", kwargs)
        prompt = kwargs["messages"][0]["content"]
        self.assertIn("ship the welcome note", prompt)
        self.assertIn("1. one", prompt)
        self.assertIn("2. two", prompt)
        self.assertIn("earlier discussion", prompt)
        self.assertIn("1. old", prompt)
        self.assertIn("Revision note", prompt)

    def test_record_plan_summary_prints_and_journals_the_generated_text(self) -> None:
        plan = self._plan()
        seen: list[dict[str, Any]] = []
        out = io.StringIO()
        with mock.patch.object(
            run_agent, "_generate_plan_summary", return_value="**Model summary**"
        ) as generate, redirect_stdout(out):
            run_agent._record_plan_summary(
                _settings(llm_agent_plan_summary=True),
                seen.append,
                "ship it",
                plan,
                revised=True,
                history="history text",
                previous_plan="previous plan text",
            )

        generate.assert_called_once()
        kwargs = generate.call_args.kwargs
        self.assertTrue(kwargs["revised"])
        self.assertEqual(kwargs["history"], "history text")
        self.assertEqual(kwargs["previous_plan"], "previous plan text")
        self.assertIn("planning summary", out.getvalue())
        self.assertIn("**Model summary**", out.getvalue())
        self.assertEqual(len(seen), 1)
        entry = seen[0]
        self.assertEqual(entry["content"], "**Model summary**")
        self.assertEqual(entry["meta"]["kind"], "plan_summary")
        self.assertEqual(entry["meta"]["label"], "planning summary")
        self.assertEqual(entry["meta"]["plan_file"], plan.path)
        self.assertTrue(entry["meta"]["revised"])
        self.assertNotIn("steps", entry["meta"])

    def test_summary_failure_logs_a_warning_and_skips_output(self) -> None:
        seen: list[dict[str, Any]] = []
        out = io.StringIO()
        with mock.patch.object(
            run_agent, "_generate_plan_summary", side_effect=RuntimeError("planner down")
        ), redirect_stdout(out), self.assertLogs(run_agent.LOGGER.name, level="WARNING") as logs:
            run_agent._record_plan_summary(
                _settings(llm_agent_plan_summary=True), seen.append, "goal", self._plan()
            )

        self.assertIn("planning summary unavailable", "\n".join(logs.output))
        self.assertNotIn("planning summary", out.getvalue())
        self.assertEqual(seen, [])

    def test_empty_summary_is_skipped_with_a_warning(self) -> None:
        seen: list[dict[str, Any]] = []
        out = io.StringIO()
        with mock.patch.object(run_agent, "_generate_plan_summary", return_value="  "), \
                redirect_stdout(out), self.assertLogs(run_agent.LOGGER.name, level="WARNING") as logs:
            run_agent._record_plan_summary(
                _settings(llm_agent_plan_summary=True), seen.append, "goal", self._plan()
            )

        self.assertIn("returned no summary", "\n".join(logs.output))
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(seen, [])

    def test_summary_is_skipped_when_disabled(self) -> None:
        seen: list[dict[str, Any]] = []
        out = io.StringIO()
        with mock.patch.object(run_agent, "_generate_plan_summary") as generate, \
                redirect_stdout(out), self.assertNoLogs(run_agent.LOGGER.name, level="WARNING"):
            run_agent._record_plan_summary(
                _settings(llm_agent_plan_summary=False), seen.append, "goal", self._plan()
            )

        generate.assert_not_called()
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(seen, [])


class PlanModeDispatchTests(unittest.TestCase):
    """``_run_goal`` routing between the four planning modes."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        _patch_durable_stores(self)
        self.turns: list[dict[str, Any]] = []
        summary = mock.patch.object(
            run_agent, "_generate_plan_summary", return_value="Concise plan summary."
        )
        self.summary_generate = summary.start()
        self.addCleanup(summary.stop)

    def _settings(self, mode: str, **overrides: Any) -> Settings:
        return _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_goal="build it",
            llm_agent_plan_mode=mode,
            **overrides,
        )

    def _turn(self, session: Any, text: str, *, label: str, fields: dict[str, Any]) -> RunResult:
        self.turns.append({"session": session, "text": text, "label": label})
        return RunResult(
            status=RunStatus.COMPLETED,
            text=f"{label} answer",
            iterations=1,
            elapsed_ms=1000.0,
        )

    def _plan(self, status: RunStatus = RunStatus.COMPLETED) -> tuple[RunResult, planner.Plan | None]:
        run = RunResult(status=status, text="# plan", elapsed_ms=500.0)
        plan = (
            planner.Plan(path=".task/plans/plan-x.md", text="# plan")
            if status is RunStatus.COMPLETED
            else None
        )
        return run, plan

    def test_off_mode_never_builds_a_planner(self) -> None:
        with mock.patch.object(run_agent, "build_session", return_value="session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase") as plan_phase, \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("off"), {})

        self.assertEqual(code, 0)
        plan_phase.assert_not_called()
        build.assert_called_once()
        self.assertEqual(build.call_args.args[0].llm_agent_plan_mode, "off")
        self.assertEqual([turn["label"] for turn in self.turns], ["goal"])

    def test_completion_notice_carries_the_summarizer_answer(self) -> None:
        recorder = RecordingNotifyChannel()
        notifier = run_agent.notify.Notifier([recorder])
        try:
            with mock.patch.object(run_agent, "build_session", return_value="session"), \
                    mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                    mock.patch.object(
                        run_agent.summary_agent,
                        "completion_summary",
                        return_value="Wrote notes.md and verified it",
                    ) as summarizer, \
                    redirect_stdout(io.StringIO()):
                code = run_agent._run_goal(self._settings("off"), {}, notifier=notifier)
        finally:
            notifier.close()
        self.assertEqual(code, 0)
        # The summary is its own sidecar call: the executor takes no extra turn.
        self.assertEqual([turn["label"] for turn in self.turns], ["goal"])
        summarizer.assert_called_once()
        self.assertEqual(summarizer.call_args.kwargs["goal"], "build it")
        self.assertEqual(summarizer.call_args.kwargs["status"], "completed")
        completions = [
            notice for notice in recorder.sent
            if notice.event == run_agent.notify.EVENT_COMPLETION
        ]
        self.assertEqual(len(completions), 1)
        self.assertIn("Wrote notes.md and verified it", completions[0].message)

    def test_inactive_notifier_skips_the_summary(self) -> None:
        notifier = run_agent.notify.Notifier([])
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent.summary_agent, "completion_summary") as summarizer, \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("off"), {}, notifier=notifier)
        self.assertEqual(code, 0)
        summarizer.assert_not_called()
        self.assertEqual([turn["label"] for turn in self.turns], ["goal"])

    def test_summary_error_falls_back_to_the_final_report(self) -> None:
        recorder = RecordingNotifyChannel()
        notifier = run_agent.notify.Notifier([recorder])
        try:
            with self.assertLogs(run_agent.LOGGER.name, level="WARNING"):
                with mock.patch.object(run_agent, "build_session", return_value="session"), \
                        mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                        mock.patch.object(
                            run_agent.summary_agent,
                            "completion_summary",
                            side_effect=RuntimeError("summary boom"),
                        ), \
                        redirect_stdout(io.StringIO()):
                    code = run_agent._run_goal(self._settings("off"), {}, notifier=notifier)
        finally:
            notifier.close()
        self.assertEqual(code, 0)
        self.assertEqual([t["label"] for t in self.turns], ["goal"])
        completions = [
            notice for notice in recorder.sent
            if notice.event == run_agent.notify.EVENT_COMPLETION
        ]
        self.assertEqual(len(completions), 1)
        self.assertIn("goal answer", completions[0].message)

    def test_off_mode_writes_the_task_manifest_and_the_run_record(self) -> None:
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("off"), {})

        self.assertEqual(code, 0)
        tasks = [path for path in (self.agent_dir / "tasks").iterdir() if path.is_dir()]
        self.assertEqual(len(tasks), 1)
        task = tasks[0]
        manifest = json.loads((task / "runtime" / "task.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["task_id"], task.name)
        self.assertEqual(manifest["goal"], "build it")
        self.assertEqual(manifest["goal_source"], "cli")
        runs = list((task / "runtime" / "runs").glob("*.json"))
        self.assertEqual(len(runs), 1)
        record = json.loads(runs[0].read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["task_id"], task.name)
        self.assertEqual(record["prompt"], "build it")
        self.assertEqual(manifest["latest_run"], record["run_id"])

    def test_the_run_record_carries_the_run_wide_usage_totals(self) -> None:
        def turn(session: Any, text: str, *, label: str, fields: dict[str, Any]) -> RunResult:
            return RunResult(
                status=RunStatus.COMPLETED,
                text="done",
                iterations=2,
                tool_calls_made=1,
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                elapsed_ms=1000.0,
            )

        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=turn), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("off"), {})

        self.assertEqual(code, 0)
        runs = list((self.agent_dir / "tasks").glob("*/runtime/runs/*.json"))
        record = json.loads(runs[0].read_text(encoding="utf-8"))
        self.assertEqual(record["fields"]["usage"]["total_tokens"], 15)
        self.assertEqual(record["fields"]["tool_calls_made"], 1)
        self.assertEqual(record["fields"]["iterations"], 2)

    def test_only_mode_stops_after_the_plan(self) -> None:
        with mock.patch.object(run_agent, "build_session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=self._plan()), \
                redirect_stdout(io.StringIO()) as out:
            code = run_agent._run_goal(self._settings("only"), {})

        self.assertEqual(code, 0)
        build.assert_not_called()
        self.assertEqual(self.turns, [])
        self.assertIn("--resume --task-id", out.getvalue())
        self.assertNotIn("--llm-agent-plan-file", out.getvalue())

    def test_only_mode_fails_when_no_plan_is_produced(self) -> None:
        failed = (RunResult(status=RunStatus.FAILED, elapsed_ms=100.0), None)
        with mock.patch.object(run_agent, "build_session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=failed), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("only"), {})

        self.assertEqual(code, 1)

    def test_only_mode_refines_before_stopping(self) -> None:
        draft = planner.Plan(path=".task/plans/plan-x.md", text="# draft")
        refined = planner.Plan(path=".task/plans/plan-x.md", text="# refined")
        plan_run = RunResult(status=RunStatus.COMPLETED, text="# plan", elapsed_ms=500.0)
        with mock.patch.object(run_agent, "build_session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(plan_run, draft)
                ), \
                mock.patch.object(
                    run_agent, "_interactive_plan_refinement", return_value=refined
                ) as refine, \
                redirect_stdout(io.StringIO()) as out:
            code = run_agent._run_goal(
                self._settings("only", llm_agent_plan_interactive=True), {}
            )

        self.assertEqual(code, 0)
        refine.assert_called_once()
        build.assert_not_called()
        self.assertIn("--resume --task-id", out.getvalue())

    def test_auto_mode_seeds_the_state_file_and_protects_it(self) -> None:
        with mock.patch.object(run_agent, "build_session", return_value="session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=self._plan()), \
                redirect_stdout(io.StringIO()) as out:
            code = run_agent._run_goal(self._settings("auto"), {})

        self.assertEqual(code, 0)
        extra = build.call_args.kwargs["extra_instructions"]
        self.assertIn(".task/plans/plan-x.md", extra)
        self.assertIn(".task/plans/plan-x.state.md", extra)
        self.assertIn("tick_checklist_item", extra)
        # Seeding happens before the executor starts, so the addendum carries real progress.
        self.assertIn("Progress: 0/1 done.", extra)
        self.assertEqual(
            build.call_args.kwargs["state_target"],
            ".task/plans/plan-x.state.md",
        )
        # The state file is the append-only record; the plan itself may be revised.
        self.assertEqual(
            build.call_args.kwargs["protected_paths"],
            (".task/plans/plan-x.state.md",),
        )
        state_files = list(self.agent_dir.glob("tasks/*/storage/plans/plan-x.state.md"))
        self.assertEqual(len(state_files), 1)
        self.assertIn("plan state .task/plans/plan-x.state.md", out.getvalue())
        # The seeded item is still open, so a reconciliation turn follows the goal turn.
        self.assertEqual([turn["label"] for turn in self.turns], ["goal", "reconcile"])
        # Three phases ran, so the combined wall clock is reported once.
        self.assertIn(
            "total elapsed=2.5s (plan=500ms goal=1.0s reconcile=1.0s)", out.getvalue()
        )

    def test_auto_mode_refines_before_seeding_the_state(self) -> None:
        draft = planner.Plan(
            path=".task/plans/plan-x.md", text="# draft\n\n## Steps\n1. old\n"
        )
        refined = planner.Plan(
            path=".task/plans/plan-x.md", text="# refined\n\n## Steps\n1. new\n"
        )
        plan_run = RunResult(status=RunStatus.COMPLETED, text="# plan", elapsed_ms=500.0)
        with mock.patch.object(run_agent, "build_session", return_value="session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(plan_run, draft)
                ), \
                mock.patch.object(
                    run_agent, "_interactive_plan_refinement", return_value=refined
                ) as refine, \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings(
                    "auto",
                    llm_agent_plan_interactive=True,
                    llm_agent_plan_summary=True,
                ),
                {},
            )

        self.assertEqual(code, 0)
        refine.assert_called_once()
        extra = build.call_args.kwargs["extra_instructions"]
        self.assertIn("Progress: 0/1 done.", extra)
        self.assertIn('Next: "new"', extra)
        # One agent-generated summary, after refinement, with the revision hint and draft as base.
        self.summary_generate.assert_called_once()
        summary_args = self.summary_generate.call_args.args
        self.assertEqual(summary_args[1], "build it")
        self.assertEqual(summary_args[2], refined)
        summary_kwargs = self.summary_generate.call_args.kwargs
        self.assertTrue(summary_kwargs["revised"])
        self.assertEqual(summary_kwargs["previous_plan"], draft.text)

    def test_auto_mode_summarizes_only_the_refined_plan_after_the_questions(self) -> None:
        draft = planner.Plan(
            path=".task/plans/plan-x.md", text="# draft\n\n## Steps\n1. old\n"
        )
        refined = planner.Plan(
            path=draft.path, text="# refined\n\n## Steps\n1. new\n"
        )
        plan_run = RunResult(status=RunStatus.COMPLETED, text="# plan", elapsed_ms=500.0)
        calls_at_questions: list[int] = []

        def refine(settings: Any, goal: str, plan: Any, **kwargs: Any) -> planner.Plan:
            calls_at_questions.append(self.summary_generate.call_count)
            return refined

        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(plan_run, draft)
                ), \
                mock.patch.object(
                    run_agent, "_interactive_plan_refinement", side_effect=refine
                ), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings(
                    "auto",
                    llm_agent_plan_interactive=True,
                    llm_agent_plan_summary=True,
                ),
                {},
            )

        self.assertEqual(code, 0)
        # No summary exists while the clarifying questions are still open.
        self.assertEqual(calls_at_questions, [0])
        self.summary_generate.assert_called_once()
        self.assertIs(self.summary_generate.call_args.args[2], refined)
        summary_kwargs = self.summary_generate.call_args.kwargs
        self.assertTrue(summary_kwargs["revised"])
        self.assertEqual(summary_kwargs["previous_plan"], draft.text)

    def test_plan_summary_is_skipped_when_disabled(self) -> None:
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=self._plan()), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings("only", llm_agent_plan_summary=False), {}
            )

        self.assertEqual(code, 0)
        self.summary_generate.assert_not_called()

    def test_auto_mode_reconciles_the_open_plan_after_the_goal(self) -> None:
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=self._plan()), \
                redirect_stdout(io.StringIO()):
            run_agent._run_goal(self._settings("auto"), {})

        reconcile = self.turns[-1]
        self.assertEqual(reconcile["label"], "reconcile")
        self.assertIn("checklist_status()", reconcile["text"])
        self.assertIn("tick_checklist_item(indexes=[", reconcile["text"])

    def test_a_failed_goal_turn_is_not_reconciled(self) -> None:
        def failing_turn(
            session: Any, text: str, *, label: str, fields: dict[str, Any]
        ) -> RunResult:
            self.turns.append({"session": session, "text": text, "label": label})
            status = RunStatus.FAILED if label == "goal" else RunStatus.COMPLETED
            return RunResult(status=status, text="stopped", elapsed_ms=1.0)

        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=failing_turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=self._plan()), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("auto"), {})

        self.assertEqual(code, 1)
        self.assertEqual([turn["label"] for turn in self.turns], ["goal"])

    def test_auto_mode_continues_without_a_plan_when_planning_fails(self) -> None:
        failed = (RunResult(status=RunStatus.FAILED, elapsed_ms=100.0), None)
        with mock.patch.object(run_agent, "build_session", return_value="session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=failed), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("auto"), {})

        self.assertEqual(code, 0)
        self.assertEqual(build.call_args.kwargs["extra_instructions"], "")

    def test_existing_mode_skips_the_planner(self) -> None:
        plan = planner.Plan(path=".task/plans/plan-x.md", text="# plan")
        with mock.patch.object(run_agent, "build_session", return_value="session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase") as plan_phase, \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=plan), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("existing"), {})

        self.assertEqual(code, 0)
        plan_phase.assert_not_called()
        self.summary_generate.assert_not_called()
        self.assertIn("## Plan", build.call_args.kwargs["extra_instructions"])
        # The loaded plan's state is open, so the goal turn is followed by a reconcile turn.
        self.assertEqual([turn["label"] for turn in self.turns], ["goal", "reconcile"])

    def test_existing_mode_fails_when_no_plan_file_is_found(self) -> None:
        with mock.patch.object(run_agent, "build_session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=None), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings("existing"), {})

        self.assertEqual(code, 2)
        build.assert_not_called()
        self.assertEqual(self.turns, [])

    def test_existing_mode_does_not_ask_plan_questions(self) -> None:
        plan = planner.Plan(path=".task/plans/plan-x.md", text="# plan")
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=plan), \
                mock.patch.object(run_agent, "_interactive_plan_refinement") as refine, \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings("existing", llm_agent_plan_interactive=True), {}
            )

        self.assertEqual(code, 0)
        refine.assert_not_called()

    def test_review_mode_replaces_the_reconcile_turn(self) -> None:
        review_run = RunResult(status=RunStatus.COMPLETED, text="reviewed", elapsed_ms=200.0)
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=self._plan()), \
                mock.patch.object(
                    run_agent, "_task_review", return_value=[("review", review_run)]
                ) as review, \
                mock.patch.object(run_agent, "_reconcile") as reconcile, \
                redirect_stdout(io.StringIO()) as out:
            code = run_agent._run_goal(
                self._settings("auto", llm_agent_task_reviewer_mode="review"), {}
            )

        self.assertEqual(code, 0)
        review.assert_called_once()
        reconcile.assert_not_called()
        self.assertIn("review=200ms", out.getvalue())

    def test_plan_off_still_runs_the_reviewer_against_the_goal(self) -> None:
        review_run = RunResult(status=RunStatus.COMPLETED, text="reviewed", elapsed_ms=200.0)
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(
                    run_agent, "_task_review", return_value=[("review", review_run)]
                ) as review, \
                redirect_stdout(io.StringIO()) as out:
            code = run_agent._run_goal(
                self._settings("off", llm_agent_task_reviewer_mode="review"), {}
            )

        self.assertEqual(code, 0)
        review.assert_called_once()
        # No plan exists, so the reviewer audits the goal rather than a checklist.
        self.assertIsNone(review.call_args.args[2])
        self.assertEqual(review.call_args.kwargs["goal"], "build it")
        self.assertIn("review=200ms", out.getvalue())

    def test_fix_mode_reports_the_review_phases(self) -> None:
        review_run = RunResult(status=RunStatus.COMPLETED, text="reviewed", elapsed_ms=200.0)
        fix_run = RunResult(status=RunStatus.COMPLETED, text="fixed", elapsed_ms=300.0)
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_plan_phase", return_value=self._plan()), \
                mock.patch.object(
                    run_agent,
                    "_task_review",
                    return_value=[("review", review_run), ("fix-1", fix_run)],
                ), \
                mock.patch.object(run_agent, "_reconcile") as reconcile, \
                redirect_stdout(io.StringIO()) as out:
            code = run_agent._run_goal(
                self._settings("auto", llm_agent_task_reviewer_mode="fix"), {}
            )

        self.assertEqual(code, 0)
        reconcile.assert_not_called()
        self.assertIn("review=200ms fix-1=300ms", out.getvalue())


class ResumeDispatchTests(unittest.TestCase):
    """``_run_goal`` reuses a resumed task's plan unless ``--replan`` is explicit."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        _patch_durable_stores(self)
        self.task_id = "2026-01-01-000000-build-it"
        (self.agent_dir / "tasks" / self.task_id).mkdir(parents=True)
        self.turns: list[dict[str, Any]] = []
        summary = mock.patch.object(
            run_agent, "_generate_plan_summary", return_value="Concise plan summary."
        )
        self.summary_generate = summary.start()
        self.addCleanup(summary.stop)

    def _settings(self, **overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "llm_agent_dir": self.agent_dir,
            "llm_agent_resume": True,
            "llm_agent_task_id": self.task_id,
            "llm_agent_goal": None,
        }
        values.update(overrides)
        return _settings(**values)

    def _turn(self, session: Any, text: str, *, label: str, fields: dict[str, Any]) -> RunResult:
        self.turns.append({"session": session, "text": text, "label": label})
        return RunResult(
            status=RunStatus.COMPLETED, text=f"{label} answer", iterations=1, elapsed_ms=1000.0
        )

    def _plan(self) -> planner.Plan:
        return planner.Plan(path=".task/plans/plan-x.md", text="# plan\n\n## Steps\n1. one")

    def test_resume_with_auto_revises_the_existing_plan_and_continues(self) -> None:
        existing = self._plan()
        revised = planner.Plan(
            path=existing.path, text="# plan\n\n## Steps\n1. one\n2. two"
        )
        plan_run = RunResult(status=RunStatus.COMPLETED, text="planned", elapsed_ms=1.0)
        prior = [{"role": "user", "content": "we agreed on the two-step plan"}]
        with mock.patch.object(run_agent, "build_session", return_value="session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(plan_run, revised)
                ) as plan_phase, \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=existing), \
                mock.patch.object(run_agent, "_reconcile", return_value=None), \
                mock.patch.object(run_agent, "read_journal", return_value=prior), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings(
                    llm_agent_plan_mode="auto",
                    llm_agent_goal="fold in the new requirement",
                    llm_agent_plan_interactive=False,
                    llm_agent_plan_summary=True,
                ),
                {},
            )

        self.assertEqual(code, 0)
        plan_phase.assert_called_once()
        kwargs = plan_phase.call_args.kwargs
        self.assertEqual(kwargs["target"], existing.path)
        self.assertIs(kwargs["base"], existing)
        self.assertIn("fold in the new requirement", plan_phase.call_args.args[1])
        self.assertIn("we agreed on the two-step plan", kwargs["history"])
        self.assertIn("## Plan to implement", build.call_args.kwargs["extra_instructions"])
        self.assertEqual([turn["label"] for turn in self.turns], ["goal"])
        # The revised plan gets a summary with the revision hint, prior history and old plan.
        self.summary_generate.assert_called_once()
        summary_args = self.summary_generate.call_args.args
        self.assertEqual(summary_args[1], "fold in the new requirement")
        self.assertEqual(summary_args[2], revised)
        summary_kwargs = self.summary_generate.call_args.kwargs
        self.assertTrue(summary_kwargs["revised"])
        self.assertEqual(summary_kwargs["previous_plan"], existing.text)
        self.assertIn("we agreed on the two-step plan", summary_kwargs["history"])

    def test_resume_with_only_revises_the_plan_and_stops(self) -> None:
        existing = self._plan()
        revised = planner.Plan(path=existing.path, text="# revised plan")
        plan_run = RunResult(status=RunStatus.COMPLETED, text="# revised plan", elapsed_ms=1.0)
        with mock.patch.object(run_agent, "build_session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(plan_run, revised)
                ) as plan_phase, \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=existing), \
                mock.patch.object(run_agent, "read_journal", return_value=[]), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings(
                    llm_agent_plan_mode="only", llm_agent_plan_interactive=False
                ),
                {},
            )

        self.assertEqual(code, 0)
        plan_phase.assert_called_once()
        build.assert_not_called()
        self.assertEqual(self.turns, [])

    def test_resume_with_no_plan_and_no_goal_refuses_to_run(self) -> None:
        with mock.patch.object(run_agent, "build_session") as build, \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=None), \
                redirect_stderr(io.StringIO()):
            code = run_agent._run_goal(self._settings(llm_agent_plan_mode="off"), {})

        self.assertEqual(code, 2)
        build.assert_not_called()
        self.assertEqual(self.turns, [])

    def test_resume_with_goal_and_no_plan_runs_the_goal_directly(self) -> None:
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=None), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings(llm_agent_plan_mode="off", llm_agent_goal="finish it"), {}
            )

        self.assertEqual(code, 0)
        self.assertEqual([turn["label"] for turn in self.turns], ["goal"])
        self.assertIn("finish it", self.turns[0]["text"])
        self.assertIn("resuming task", self.turns[0]["text"])

    def test_resume_orientation_carries_the_prior_transcript(self) -> None:
        prior = [
            {"role": "assistant", "content": "I already fixed the hooks ordering bug."},
            {"role": "user", "content": "continue"},
        ]
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=self._plan()), \
                mock.patch.object(run_agent, "read_journal", return_value=prior), \
                mock.patch.object(run_agent, "_reconcile", return_value=None), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(self._settings(llm_agent_plan_mode="off"), {})

        self.assertEqual(code, 0)
        first_turn = self.turns[0]["text"]
        self.assertIn("UNVERIFIED", first_turn)
        self.assertIn("hooks ordering bug", first_turn)

    def test_replan_rewrites_the_same_plan_file_from_the_existing_base(self) -> None:
        plan = self._plan()
        revised = planner.Plan(path=plan.path, text="# revised plan")
        plan_run = RunResult(status=RunStatus.COMPLETED, text="# revised plan", elapsed_ms=200.0)
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(
                    run_agent, "_plan_phase", return_value=(plan_run, revised)
                ) as plan_phase, \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=plan), \
                mock.patch.object(run_agent, "_reconcile", return_value=None), \
                mock.patch.object(run_agent, "read_journal", return_value=[]), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings(llm_agent_plan_mode="off", llm_agent_replan=True), {}
            )

        self.assertEqual(code, 0)
        plan_phase.assert_called_once()
        self.assertEqual(plan_phase.call_args.kwargs["target"], plan.path)
        self.assertIs(plan_phase.call_args.kwargs["base"], plan)

    def test_resume_passes_prior_journals_to_the_task_review(self) -> None:
        journal = [{"role": "user", "content": "previous run"}]
        with mock.patch.object(run_agent, "build_session", return_value="session"), \
                mock.patch.object(run_agent, "_turn", side_effect=self._turn), \
                mock.patch.object(run_agent, "_load_existing_plan", return_value=self._plan()), \
                mock.patch.object(run_agent, "read_journal", return_value=journal), \
                mock.patch.object(run_agent, "_task_review", return_value=[]) as review, \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(
                self._settings(
                    llm_agent_plan_mode="off", llm_agent_task_reviewer_mode="review"
                ),
                {},
            )

        self.assertEqual(code, 0)
        self.assertEqual(review.call_args.kwargs["evidence_messages"], journal)

    def test_task_id_alone_implies_resume(self) -> None:
        self.assertTrue(run_agent._resume_requested(_settings(llm_agent_task_id="abc")))
        self.assertTrue(run_agent._resume_requested(_settings(llm_agent_resume=True)))
        self.assertFalse(run_agent._resume_requested(_settings()))


class ResumeIntroTests(unittest.TestCase):
    """The resume orientation names the task and tells the executor to check first."""

    def test_non_resume_returns_the_turn_unchanged(self) -> None:
        self.assertEqual(
            run_agent._first_turn(
                "do it", resume=False, task_id="t", prior_messages=[], has_plan=False
            ),
            "do it",
        )

    def test_resume_names_the_task_and_says_to_check_first(self) -> None:
        text = run_agent._first_turn(
            "do it",
            resume=True,
            task_id="2026-01-01-000000-x",
            prior_messages=[],
            has_plan=True,
        )

        self.assertIn("resuming task `2026-01-01-000000-x`", text)
        self.assertIn("check what exists", text)
        self.assertIn(".task/evidence/", text)
        self.assertTrue(text.endswith("do it"))

    def test_resume_without_a_plan_points_at_the_workspace(self) -> None:
        text = run_agent._resume_intro("t", [], has_plan=False)

        self.assertIn("list the workspace", text)
        self.assertNotIn("plan state above", text)

    def test_prior_transcript_is_labelled_unverified(self) -> None:
        text = run_agent._resume_intro(
            "t", [{"role": "assistant", "content": "fixed the bug"}], has_plan=False
        )

        self.assertIn("UNVERIFIED", text)
        self.assertIn("fixed the bug", text)

    def test_empty_prior_transcript_adds_no_block(self) -> None:
        text = run_agent._resume_intro("t", [], has_plan=False)

        self.assertNotIn("UNVERIFIED", text)

    def test_only_the_transcript_tail_is_included(self) -> None:
        prior = [{"role": "assistant", "content": f"message-{i}"} for i in range(100)]

        text = run_agent._resume_intro("t", prior, has_plan=False)

        self.assertNotIn("message-0", text)
        self.assertIn("message-99", text)

    def test_the_recorded_goal_and_last_run_are_named(self) -> None:
        text = run_agent._resume_intro(
            "t",
            [],
            has_plan=False,
            goal="build the thing",
            last_run={"run_id": "abc123", "status": "completed"},
        )

        self.assertIn("Original goal: build the thing", text)
        self.assertIn("Previous run (abc123) ended completed.", text)

    def test_no_goal_or_last_run_adds_no_line(self) -> None:
        text = run_agent._resume_intro("t", [], has_plan=False)

        self.assertNotIn("Original goal:", text)
        self.assertNotIn("Previous run", text)

    def test_evidence_skips_reviewer_turns_but_keeps_the_work(self) -> None:
        messages = [
            {"role": "user", "content": "the goal"},
            {"role": "assistant", "content": "reviewer chatter", "meta": {"scope": "task_reviewer"}},
            {"role": "assistant", "content": "the executor work"},
        ]
        evidence = run_agent._run_evidence(messages)

        self.assertNotIn("reviewer chatter", evidence)
        self.assertIn("the executor work", evidence)
        digest = run_agent.planner.conversation_digest(messages, total_chars=1000)
        self.assertNotIn("reviewer chatter", digest)
        self.assertIn("the executor work", digest)


class TaskReviewDispatchTests(unittest.TestCase):
    """``_task_review`` verifies, fixes and reports; a failed audit never loses ticks."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.agent_dir.mkdir(parents=True)

    def _plan(self, state_text: str = "- [ ] one\n- [ ] two\n") -> planner.Plan:
        state = self.agent_dir / "plans" / "p.state.md"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(state_text, encoding="utf-8")
        return planner.Plan(path="plans/p.md", text="", state="plans/p.state.md")

    def _settings(self, mode: str, **overrides: Any) -> Settings:
        return _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_task_reviewer_mode=mode,
            **overrides,
        )

    def _run(
        self,
        passes: list[tuple[str, RunStatus, str | None]],
        *,
        mode: str = "review",
        state_text: str = "- [ ] one\n- [ ] two\n",
        turn_status: RunStatus = RunStatus.COMPLETED,
        memory_store: Any = None,
        **overrides: Any,
    ) -> tuple[list[tuple[str, RunResult]], list[dict[str, Any]], list[dict[str, Any]], mock.Mock, str]:
        plan = self._plan(state_text)
        session = mock.Mock()
        session.history = []
        pending = list(passes)
        reviews: list[dict[str, Any]] = []
        fixes: list[dict[str, Any]] = []

        def fake_review(
            reviewer: Any,
            prompt: str,
            *,
            label: str,
            fields: dict[str, Any],
            banner: str,
        ) -> RunResult:
            reviews.append({"label": label, "prompt": prompt, "banner": banner})
            text, status, new_state = pending.pop(0)
            if new_state is not None:
                (self.agent_dir / "plans" / "p.state.md").write_text(new_state, encoding="utf-8")
            return RunResult(status=status, text=text, elapsed_ms=1.0)

        def fake_turn(
            session_: Any, text: str, *, label: str, fields: dict[str, Any]
        ) -> RunResult:
            fixes.append({"label": label, "text": text})
            return RunResult(status=turn_status, text=f"{label} answer", elapsed_ms=1.0)

        reconciled = RunResult(status=RunStatus.COMPLETED, text="reconciled", elapsed_ms=1.0)
        with mock.patch.object(run_agent, "_review_turn", side_effect=fake_review), \
                mock.patch.object(run_agent, "_turn", side_effect=fake_turn), \
                mock.patch.object(run_agent, "_reconcile", return_value=reconciled) as reconcile, \
                redirect_stdout(io.StringIO()) as out:
            phases = run_agent._task_review(
                session,
                self._settings(mode, **overrides),
                plan,
                task_root=None,
                fields={},
                memory_store=memory_store,
            )
        return phases, reviews, fixes, reconcile, out.getvalue()

    def test_review_mode_verifies_even_a_complete_state(self) -> None:
        phases, reviews, fixes, reconcile, _ = self._run(
            [("all verified", RunStatus.COMPLETED, None)],
            state_text="- [x] one\n- [x] two\n",
        )

        self.assertEqual([entry["label"] for entry in reviews], ["review"])
        self.assertEqual(fixes, [])
        self.assertEqual([label for label, _ in phases], ["review"])
        reconcile.assert_not_called()

    def test_review_prints_start_and_done_lines(self) -> None:
        _phases, _reviews, _fixes, _reconcile, out = self._run(
            [("all verified", RunStatus.COMPLETED, None)],
        )

        self.assertIn("task review (review): 0/2 steps ticked, verifying", out)
        self.assertIn(
            "task review (review) done: 0/2 steps ticked (+0), completed", out
        )

    def test_the_review_prompt_names_the_evidence_directory(self) -> None:
        _phases, reviews, _fixes, _reconcile, _out = self._run(
            [("all verified", RunStatus.COMPLETED, None)],
        )

        self.assertIn("Evidence: `evidence/`", reviews[0]["prompt"])
        self.assertIn("do not guess", reviews[0]["prompt"])

    def test_review_mode_leaves_an_incomplete_audit_as_is(self) -> None:
        phases, _, fixes, reconcile, _ = self._run(
            [("step 2 missing", RunStatus.COMPLETED, "- [ ] one\n- [ ] two\n")]
        )

        self.assertEqual(fixes, [])
        self.assertEqual([label for label, _ in phases], ["review"])
        reconcile.assert_not_called()

    def test_fix_mode_feeds_the_reviewer_text_back(self) -> None:
        phases, reviews, fixes, reconcile, _ = self._run(
            [
                ("step 2 is missing", RunStatus.COMPLETED, "- [ ] one\n- [ ] two\n"),
                ("fixed", RunStatus.COMPLETED, "- [x] one\n- [x] two\n"),
            ],
            mode="fix",
        )

        self.assertEqual([entry["label"] for entry in reviews], ["review", "review-2"])
        self.assertEqual([entry["label"] for entry in fixes], ["fix-1"])
        self.assertIn("step 2 is missing", fixes[0]["text"])
        self.assertEqual([label for label, _ in phases], ["review", "fix-1", "review-2"])
        reconcile.assert_not_called()

    def test_fix_mode_stops_at_the_round_cap(self) -> None:
        phases, reviews, fixes, reconcile, _ = self._run(
            [
                ("missing", RunStatus.COMPLETED, "- [ ] one\n- [ ] two\n"),
                ("still missing", RunStatus.COMPLETED, "- [ ] one\n- [ ] two\n"),
            ],
            mode="fix",
            llm_agent_task_reviewer_max_rounds=1,
        )

        self.assertEqual([entry["label"] for entry in fixes], ["fix-1"])
        self.assertEqual(len(reviews), 2)
        self.assertEqual([label for label, _ in phases], ["review", "fix-1", "review-2"])
        reconcile.assert_not_called()

    def test_a_failed_review_falls_back_to_reconcile(self) -> None:
        phases, _, _, reconcile, _ = self._run([("boom", RunStatus.FAILED, None)])

        reconcile.assert_called_once()
        self.assertEqual([label for label, _ in phases], ["review", "reconcile"])

    def test_an_aborted_fix_turn_falls_back_to_reconcile(self) -> None:
        phases, _, fixes, reconcile, _ = self._run(
            [("missing", RunStatus.COMPLETED, "- [ ] one\n- [ ] two\n")],
            mode="fix",
            turn_status=RunStatus.ABORTED,
        )

        self.assertEqual([entry["label"] for entry in fixes], ["fix-1"])
        reconcile.assert_called_once()
        self.assertEqual([label for label, _ in phases], ["review", "fix-1", "reconcile"])

    def test_zero_steps_reviews_against_the_goal(self) -> None:
        phases, reviews, _, reconcile, out = self._run(
            [("goal met", RunStatus.COMPLETED, None)], state_text=""
        )

        self.assertEqual([entry["label"] for entry in reviews], ["review"])
        self.assertIn("Verify the task", reviews[0]["prompt"])
        self.assertIn("without a plan", reviews[0]["prompt"])
        self.assertIn("verifying against the goal", out)
        self.assertEqual([label for label, _ in phases], ["review"])
        reconcile.assert_not_called()

    def test_investigate_is_offered_when_a_memory_store_is_given(self) -> None:
        store = MemoryStore(PathSandbox(self.agent_dir), "memory")
        plan = self._plan()
        session = mock.Mock()
        session.history = []
        with mock.patch.object(
            run_agent.task_reviewer_agent, "build_task_reviewer", return_value=mock.Mock()
        ) as build, mock.patch.object(
            run_agent,
            "_review_turn",
            return_value=RunResult(status=RunStatus.COMPLETED, text="ok", elapsed_ms=1.0),
        ), mock.patch.object(
            run_agent, "_reconcile", return_value=None
        ), redirect_stdout(io.StringIO()):
            run_agent._task_review(
                session,
                self._settings("review", llm_agent_tool_disabled=""),
                plan,
                task_root=None,
                fields={},
                memory_store=store,
            )

        extra = build.call_args.kwargs["extra_toolsets"]
        names = {name for toolset in extra for name in toolset.names}
        self.assertIn("investigate", names)

    def test_the_reviewer_session_gets_the_journal_and_stop_control(self) -> None:
        plan = self._plan()
        session = mock.Mock()
        session.history = []
        journal: list[dict[str, Any]] = []
        control = lambda: None  # noqa: E731 - a plain stop-control callable
        captured: dict[str, Any] = {}

        class _FakeReviewer:
            def __init__(self, client: Any, agent: Any, **kwargs: Any) -> None:
                captured.update(kwargs)

            def send(self, prompt: str) -> RunResult:
                return RunResult(status=RunStatus.COMPLETED, text="all verified", elapsed_ms=1.0)

        with mock.patch.object(run_agent, "ChatSession", _FakeReviewer), \
                mock.patch.object(run_agent, "_reconcile", return_value=None), \
                redirect_stdout(io.StringIO()):
            run_agent._task_review(
                session,
                self._settings("review"),
                plan,
                task_root=None,
                fields={},
                journal=journal.append,
                control=control,
            )

        self.assertIs(captured.get("control"), control)
        self.assertTrue(callable(captured.get("journal")))
        # The wrapper tags each reviewer entry with its scope and label, keeping a notice's kind.
        captured["journal"](
            {
                "role": "user",
                "content": "guard notice",
                "meta": {"kind": "notice", "subtype": "guard"},
            }
        )
        self.assertEqual(journal[-1]["meta"]["scope"], "task_reviewer")
        self.assertEqual(journal[-1]["meta"]["label"], "review")
        self.assertEqual(journal[-1]["meta"]["kind"], "notice")

    def test_a_pending_stop_skips_the_fix_round_and_the_reconcile(self) -> None:
        from client.tool_loop import TurnControl

        plan = self._plan()
        session = mock.Mock()
        session.history = []
        stop = lambda: TurnControl(action="stop")  # noqa: E731 - a plain stop-control callable
        with mock.patch.object(
            run_agent,
            "_review_turn",
            return_value=RunResult(status=RunStatus.COMPLETED, text="missing", elapsed_ms=1.0),
        ), mock.patch.object(run_agent, "_reconcile") as reconcile, redirect_stdout(
            io.StringIO()
        ):
            phases = run_agent._task_review(
                session, self._settings("fix"), plan, task_root=None, fields={}, control=stop
            )

        self.assertEqual([label for label, _ in phases], ["review"])
        reconcile.assert_not_called()



class ReviewOnlyTests(unittest.TestCase):
    """``_review_only`` audits an existing task without running a goal."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.agent_dir = root / "agent_dir"
        self.workspace = root / "workspace"
        self.storage = self.agent_dir / "tasks" / "2026-01-02-030405-goal" / "storage"
        self.runtime = self.agent_dir / "tasks" / "2026-01-02-030405-goal" / "runtime"
        for path in (self.agent_dir, self.workspace, self.storage, self.runtime):
            path.mkdir(parents=True, exist_ok=True)
        _patch_durable_stores(self)

    def _layout(self) -> TaskLayout:
        return TaskLayout(
            task_id="2026-01-02-030405-goal",
            container=self.agent_dir,
            workspace=self.workspace,
            storage=self.storage,
            runtime=self.runtime,
        )

    def _settings(self, **overrides: Any) -> Settings:
        return _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_workspace=self.workspace,
            llm_agent_task_review_only=True,
            **overrides,
        )

    def _run(
        self, *, total: int = 2, phases: list[tuple[str, RunResult]] | None = None
    ) -> tuple[int, mock.Mock, mock.Mock, mock.Mock, str]:
        plan = planner.Plan(path=".task/plans/p.md", text="## Steps\n1. one\n", state="")
        review_run = RunResult(status=RunStatus.COMPLETED, text="assessment", elapsed_ms=1.0)
        result = phases if phases is not None else [("review", review_run)]
        review = mock.Mock(return_value=result)
        with mock.patch.object(
            run_agent, "resolve_task", return_value=self._layout()
        ) as resolve, mock.patch.object(
            run_agent, "_load_existing_plan", return_value=plan
        ), mock.patch.object(
            run_agent.planner, "plan_progress", return_value=(0, total, None)
        ), mock.patch.object(
            run_agent, "read_journal", return_value=[{"role": "user", "content": "go"}]
        ) as journal, mock.patch.object(
            run_agent, "_report_plan_status"
        ), mock.patch.object(
            run_agent, "_task_review", review
        ), redirect_stdout(io.StringIO()) as out:
            code = run_agent._review_only(self._settings(), {})
        return code, review, resolve, journal, out.getvalue()

    def test_it_audits_the_selected_task_without_a_goal(self) -> None:
        code, review, resolve, journal, _ = self._run()

        self.assertEqual(code, 0)
        self.assertTrue(resolve.call_args.kwargs["resume"])
        self.assertIsNone(review.call_args.args[0])
        self.assertEqual(
            review.call_args.kwargs["evidence_messages"],
            [{"role": "user", "content": "go"}],
        )
        journal.assert_called_once()

    def test_fix_mode_builds_an_executor_session(self) -> None:
        plan = planner.Plan(path=".task/plans/p.md", text="## Steps\n1. one\n", state="")
        session = mock.Mock()
        review = mock.Mock(return_value=[])
        with mock.patch.object(
            run_agent, "resolve_task", return_value=self._layout()
        ), mock.patch.object(
            run_agent, "_load_existing_plan", return_value=plan
        ), mock.patch.object(
            run_agent.planner, "plan_progress", return_value=(0, 2, None)
        ), mock.patch.object(
            run_agent, "read_journal", return_value=[]
        ), mock.patch.object(
            run_agent, "_report_plan_status"
        ), mock.patch.object(
            run_agent, "build_session", return_value=session
        ) as build, mock.patch.object(
            run_agent, "_task_review", review
        ), redirect_stdout(io.StringIO()):
            run_agent._review_only(
                self._settings(llm_agent_task_reviewer_mode="fix"), {}
            )

        build.assert_called_once()
        self.assertIs(review.call_args.args[0], session)

    def test_a_missing_plan_reviews_against_the_goal(self) -> None:
        review_run = RunResult(status=RunStatus.COMPLETED, text="ok", elapsed_ms=1.0)
        review = mock.Mock(return_value=[("review", review_run)])
        with mock.patch.object(
            run_agent, "resolve_task", return_value=self._layout()
        ), mock.patch.object(
            run_agent, "_load_existing_plan", return_value=None
        ), mock.patch.object(
            run_agent, "read_journal", return_value=[{"role": "user", "content": "go"}]
        ), mock.patch.object(
            run_agent, "_task_review", review
        ), redirect_stdout(io.StringIO()):
            code = run_agent._review_only(self._settings(), {})

        self.assertEqual(code, 0)
        self.assertIsNone(review.call_args.args[2])
        self.assertEqual(
            review.call_args.kwargs["evidence_messages"],
            [{"role": "user", "content": "go"}],
        )

    def test_zero_plan_steps_still_reviews_against_the_goal(self) -> None:
        plan = planner.Plan(path=".task/plans/p.md", text="", state="")
        review_run = RunResult(status=RunStatus.COMPLETED, text="ok", elapsed_ms=1.0)
        review = mock.Mock(return_value=[("review", review_run)])
        with mock.patch.object(
            run_agent, "resolve_task", return_value=self._layout()
        ), mock.patch.object(
            run_agent, "_load_existing_plan", return_value=plan
        ), mock.patch.object(
            run_agent.planner, "plan_progress", return_value=(0, 0, None)
        ), mock.patch.object(
            run_agent, "read_journal", return_value=[]
        ), mock.patch.object(
            run_agent, "_report_plan_status"
        ), mock.patch.object(
            run_agent, "_task_review", review
        ), redirect_stdout(io.StringIO()):
            code = run_agent._review_only(self._settings(), {})

        self.assertEqual(code, 0)
        review.assert_called_once()

    def test_a_failed_review_exits_one(self) -> None:
        failed = RunResult(status=RunStatus.FAILED, text=None, elapsed_ms=1.0)
        code, _, _, _, _ = self._run(phases=[("review", failed)])

        self.assertEqual(code, 1)

    def test_a_review_that_could_not_run_exits_one(self) -> None:
        code, _, _, _, _ = self._run(phases=[])

        self.assertEqual(code, 1)


class ReconcileTests(unittest.TestCase):
    """The closing turn runs only while the state file still has open steps."""
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.agent_dir.mkdir(parents=True)

    def _plan(self, state_text: str | None) -> planner.Plan:
        if state_text is not None:
            state = self.agent_dir / "plans" / "p.state.md"
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_text(state_text, encoding="utf-8")
        return planner.Plan(path="plans/p.md", text="", state="plans/p.state.md")

    def test_a_complete_plan_needs_no_reconciliation(self) -> None:
        plan = self._plan("- [x] one\n- [x] two\n")

        with mock.patch.object(run_agent, "_turn") as turn:
            result = run_agent._reconcile(
                mock.Mock(),
                _settings(llm_agent_dir=self.agent_dir),
                plan,
                task_root=None,
                fields={},
            )

        self.assertIsNone(result)
        turn.assert_not_called()

    def test_a_missing_state_file_needs_no_reconciliation(self) -> None:
        plan = self._plan(None)

        with mock.patch.object(run_agent, "_turn") as turn:
            result = run_agent._reconcile(
                mock.Mock(),
                _settings(llm_agent_dir=self.agent_dir),
                plan,
                task_root=None,
                fields={},
            )

        self.assertIsNone(result)
        turn.assert_not_called()


class TaskFlagTests(unittest.TestCase):
    """The short ``--resume`` / ``--task-id`` CLI flags map onto Settings."""

    def test_bare_resume_expands_to_a_true_value(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--resume"]),
            ["x", "--llm-agent-resume=true"],
        )

    def test_resume_with_an_explicit_value_is_kept(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--resume", "false"]),
            ["x", "--llm-agent-resume", "false"],
        )

    def test_resume_equals_form_is_kept(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--resume=false"]),
            ["x", "--llm-agent-resume=false"],
        )

    def test_bare_replan_expands_to_a_true_value(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--replan"]),
            ["x", "--llm-agent-replan=true"],
        )

    def test_replan_equals_form_is_kept(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--replan=false"]),
            ["x", "--llm-agent-replan=false"],
        )

    def test_task_id_maps_to_the_settings_flag(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--resume", "--task-id", "abc"]),
            ["x", "--llm-agent-resume=true", "--llm-agent-task-id", "abc"],
        )

    def test_unrelated_flags_pass_through(self) -> None:
        argv = ["x", "--llm-agent-goal", "do it", "--task-id=abc"]
        self.assertEqual(
            run_agent._normalize_cli_flags(argv),
            ["x", "--llm-agent-goal", "do it", "--llm-agent-task-id=abc"],
        )

    def test_workspace_maps_to_the_settings_flag(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--workspace", "/tmp/ws"]),
            ["x", "--llm-agent-workspace", "/tmp/ws"],
        )

    def test_workspace_equals_form_is_kept(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--workspace=/tmp/ws"]),
            ["x", "--llm-agent-workspace=/tmp/ws"],
        )

    def test_workspace_normalizes_through_settings(self) -> None:
        argv = run_agent._normalize_cli_flags(["x", "--workspace", "/tmp/ext"])
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=argv[1:], _env_file=None, api_key="none")

        self.assertEqual(settings.llm_agent_workspace, Path("/tmp/ext"))

    def test_goal_maps_to_the_settings_flag(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--goal", "do it"]),
            ["x", "--llm-agent-goal", "do it"],
        )

    def test_goal_equals_form_is_kept(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--goal=do it"]),
            ["x", "--llm-agent-goal=do it"],
        )

    def test_goal_file_maps_to_the_settings_flag(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--goal-file", "brief.md"]),
            ["x", "--llm-agent-goal-file", "brief.md"],
        )

    def test_plan_mode_maps_to_the_settings_flag(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--plan-mode", "only"]),
            ["x", "--llm-agent-plan-mode", "only"],
        )

    def test_shortcuts_normalize_through_settings(self) -> None:
        argv = run_agent._normalize_cli_flags(
            ["x", "--goal-file", "brief.md", "--plan-mode", "auto"]
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=argv[1:], _env_file=None, api_key="none")

        self.assertEqual(settings.llm_agent_goal_file, "brief.md")
        self.assertEqual(settings.llm_agent_plan_mode, "auto")

    def test_normalized_flags_parse_through_settings(self) -> None:
        argv = run_agent._normalize_cli_flags(["x", "--resume", "--task-id", "abc"])
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=argv[1:], _env_file=None, api_key="none")

        self.assertTrue(settings.llm_agent_resume)
        self.assertEqual(settings.llm_agent_task_id, "abc")

    def test_review_only_maps_to_the_settings_flag(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--review-only"]),
            ["x", "--llm-agent-task-review-only=true"],
        )

    def test_review_only_equals_form_is_kept(self) -> None:
        self.assertEqual(
            run_agent._normalize_cli_flags(["x", "--review-only=false"]),
            ["x", "--llm-agent-task-review-only=false"],
        )

    def test_review_only_parses_through_settings(self) -> None:
        argv = run_agent._normalize_cli_flags(["x", "--review-only", "--task-id", "abc"])
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=argv[1:], _env_file=None, api_key="none")

        self.assertTrue(settings.llm_agent_task_review_only)
        self.assertEqual(settings.llm_agent_task_id, "abc")


class GoalResolutionTests(unittest.TestCase):
    """Inline goal text and goal files are mutually exclusive."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_inline_goal_is_returned(self) -> None:
        self.assertEqual(run_agent._resolve_goal(_settings(llm_agent_goal="do it")), "do it")

    def test_goal_file_is_read_and_stripped(self) -> None:
        path = self.root / "brief.md"
        path.write_text("# Brief\n\nDo the thing.\n", encoding="utf-8")

        self.assertEqual(
            run_agent._resolve_goal(_settings(llm_agent_goal_file=str(path))),
            "# Brief\n\nDo the thing.",
        )

    def test_both_sources_are_rejected(self) -> None:
        path = self.root / "brief.md"
        path.write_text("x", encoding="utf-8")

        with self.assertRaises(ValueError):
            run_agent._resolve_goal(
                _settings(llm_agent_goal="inline", llm_agent_goal_file=str(path))
            )

    def test_missing_goal_file_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_agent._resolve_goal(
                _settings(llm_agent_goal_file=str(self.root / "missing.md"))
            )

    def test_empty_goal_file_raises(self) -> None:
        path = self.root / "empty.md"
        path.write_text("   \n", encoding="utf-8")

        with self.assertRaises(ValueError):
            run_agent._resolve_goal(_settings(llm_agent_goal_file=str(path)))

    def test_no_goal_returns_none(self) -> None:
        self.assertIsNone(run_agent._resolve_goal(_settings()))

    def test_goal_file_limit_comes_from_settings(self) -> None:
        path = self.root / "brief.md"
        path.write_text("x" * 20, encoding="utf-8")

        with self.assertRaises(ValueError) as raised:
            run_agent._resolve_goal(
                _settings(llm_agent_goal_file=str(path), llm_agent_goal_file_max_bytes=10)
            )

        self.assertIn("limit 10", str(raised.exception))


class GoalFileRunTests(unittest.TestCase):
    """``_run_goal`` reads the goal from a file and rejects two sources."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.agent_dir = self.root / "agent_dir"
        _patch_durable_stores(self)

    def test_goal_file_text_is_used_as_the_goal(self) -> None:
        brief = self.root / "brief.md"
        brief.write_text("# Brief\n\nDo it.\n", encoding="utf-8")
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_plan_mode="off",
            llm_agent_goal=None,
            llm_agent_goal_file=str(brief),
        )
        seen: list[str] = []

        def turn(session: Any, text: str, *, label: str, fields: dict[str, Any]) -> RunResult:
            seen.append(text)
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        with mock.patch.object(run_agent, "build_session", return_value="s"), \
                mock.patch.object(run_agent, "_turn", side_effect=turn), \
                redirect_stdout(io.StringIO()):
            code = run_agent._run_goal(settings, {})

        self.assertEqual(code, 0)
        self.assertEqual(seen, ["# Brief\n\nDo it."])

    def test_both_goal_sources_exit_two(self) -> None:
        brief = self.root / "brief.md"
        brief.write_text("x", encoding="utf-8")
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_goal="inline",
            llm_agent_goal_file=str(brief),
        )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = run_agent._run_goal(settings, {})

        self.assertEqual(code, 2)
        self.assertIn("only one", err.getvalue())


class InvestigatorBudgetTests(unittest.TestCase):
    """The sub-agent budgets map to per-turn tool-loop limits."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_subagent_budgets_map_to_per_turn_limits(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir,
            llm_agent_subagent_max_loop=11,
            llm_agent_subagent_max_calls=7,
        )
        files = FileTools(settings.llm_agent_dir, task_root=self.agent_dir / "task")
        assert files.task_sandbox is not None
        evidence = EvidenceSink(files.task_sandbox, "evidence")

        with mock.patch.object(run_agent, "ChatSession") as session_cls:
            session_cls.return_value.send.return_value = RunResult(
                status=RunStatus.COMPLETED, text="ok"
            )
            runner = run_agent._investigator(settings, files, evidence)
            runner("objective")

        agent = session_cls.call_args.args[1]
        self.assertEqual(agent.model_kwargs["max_agent_loop"], 11)
        self.assertEqual(agent.model_kwargs["max_tool_calls_per_loop"], 7)

    def test_subagent_web_tools_follow_the_configuration(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, web_search_url="http://s/search")
        files = FileTools(settings.llm_agent_dir, task_root=self.agent_dir / "task")
        assert files.task_sandbox is not None
        evidence = EvidenceSink(files.task_sandbox, "evidence")

        with mock.patch.object(run_agent, "ChatSession") as session_cls:
            session_cls.return_value.send.return_value = RunResult(
                status=RunStatus.COMPLETED, text="ok"
            )
            run_agent._investigator(settings, files, evidence)("objective")

        agent = session_cls.call_args.args[1]
        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("web_search", names)
        self.assertNotIn("web_fetch", names)
        self.assertEqual(set(agent.handlers or {}), set(names))


class WebConfigWarningTests(unittest.TestCase):
    """An endpoint that is not configured must be visible to the operator."""

    def test_missing_endpoints_are_named(self) -> None:
        with self.assertLogs(run_agent.LOGGER, level="WARNING") as logs:
            run_agent._warn_web_tools(_settings())

        text = "\n".join(logs.output)
        self.assertIn("WEB_SEARCH_URL", text)
        self.assertIn("WEB_FETCH_URL", text)

    def test_configured_endpoints_warn_nothing(self) -> None:
        with self.assertNoLogs(run_agent.LOGGER, level="WARNING"):
            run_agent._warn_web_tools(
                _settings(web_search_url="http://s", web_fetch_url="http://f")
            )

    def test_disabled_tools_are_not_reported(self) -> None:
        with self.assertNoLogs(run_agent.LOGGER, level="WARNING"):
            run_agent._warn_web_tools(_settings(llm_agent_tools=False))


class AgentMaxTokensWiringTests(unittest.TestCase):
    """Per-agent max-token settings map onto model_kwargs (0 -> unlimited)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_executor_sends_no_max_tokens_when_unset(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, default_max_tokens=999)
        )

        self.assertIsNone(agent.model_kwargs["max_tokens"])

    def test_executor_sends_the_configured_max_tokens(self) -> None:
        agent = build_agent(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_max_tokens=1234)
        )

        self.assertEqual(agent.model_kwargs["max_tokens"], 1234)

    def test_subagent_sends_no_max_tokens_when_unset(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, default_max_tokens=999)
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)

        agent = run_agent._investigator_agent(settings, file_tools, evidence)

        self.assertIsNone(agent.model_kwargs["max_tokens"])

    def test_subagent_sends_the_configured_max_tokens(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir, llm_agent_subagent_max_tokens=1234
        )
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)

        agent = run_agent._investigator_agent(settings, file_tools, evidence)

        self.assertEqual(agent.model_kwargs["max_tokens"], 1234)


class BrowserConsoleTests(unittest.TestCase):
    """The browser delegation prints one concise start line and one done line."""

    def test_the_event_printer_is_one_line_each(self) -> None:
        with redirect_stdout(io.StringIO()) as out:
            run_agent._browser_event(
                {"phase": "start", "objective": "check the pricing page", "url": "https://x"}
            )
            run_agent._browser_event(
                {
                    "phase": "done",
                    "elapsed_s": 18.4,
                    "tool_calls": 12,
                    "screenshots": 3,
                    "stop": "completed",
                }
            )

        lines = [line for line in out.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertIn("browser_explore", lines[0])
        self.assertIn("check the pricing page", lines[0])
        self.assertIn("https://x", lines[0])
        self.assertIn("18.4s", lines[1])
        self.assertIn("12 calls", lines[1])
        self.assertIn("3 shots", lines[1])
        self.assertIn("completed", lines[1])

    def test_a_long_objective_is_shortened(self) -> None:
        with redirect_stdout(io.StringIO()) as out:
            run_agent._browser_event(
                {"phase": "start", "objective": "x" * 400, "url": ""}
            )

        self.assertNotIn("x" * 400, out.getvalue())


class NotifyingPrompterTests(unittest.TestCase):
    """The exec ``prompt=`` wrapper: a desktop pop-up around the approval ask."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = str(Path(self._tmp.name) / ".agent")
        self.recorder = RecordingNotifyChannel()
        self.notifier = run_agent.notify.Notifier([self.recorder])

    def _ask(self, prompter, request: dict[str, Any], outcome: str = "approved"):
        with (
            mock.patch.object(run_agent, "prompt_approval", return_value=outcome) as approval,
            mock.patch.object(run_agent.prompt_io, "can_ask", return_value=True),
        ):
            result = prompter(request, 30)
        return result, approval

    def test_can_ask_true_notifies_then_approves(self) -> None:
        prompter = run_agent._notifying_prompter(self.notifier)
        request = {"risk": "high", "purpose": f"p {id(self)}"}
        result, approval = self._ask(prompter, request)
        self.assertEqual(result, "approved")
        approval.assert_called_once_with(request, 30)
        events = [n.event for n in self.recorder.sent]
        self.assertEqual(events, ["approval"])

    def test_permissive_timeout_adds_the_silent_notice(self) -> None:
        prompter = run_agent._notifying_prompter(self.notifier)
        request = {"risk": "low", "purpose": f"q {id(self)}", "on_timeout": "approve"}
        result, _ = self._ask(prompter, request, outcome="timeout")
        self.assertEqual(result, "timeout")
        events = [n.event for n in self.recorder.sent]
        self.assertEqual(events, ["approval", "approval_silent"])

    def test_plain_timeout_without_on_timeout_gets_no_rear_view(self) -> None:
        prompter = run_agent._notifying_prompter(self.notifier)
        request = {"risk": "low", "purpose": f"r {id(self)}"}
        result, _ = self._ask(prompter, request, outcome="timeout")
        self.assertEqual(result, "timeout")
        events = [n.event for n in self.recorder.sent]
        self.assertEqual(events, ["approval"])

    def test_denied_outcome_has_no_silent_notice(self) -> None:
        prompter = run_agent._notifying_prompter(self.notifier)
        request = {"risk": "low", "purpose": f"s {id(self)}", "on_timeout": "approve"}
        result, _ = self._ask(prompter, request, outcome="denied")
        self.assertEqual(result, "denied")
        events = [n.event for n in self.recorder.sent]
        self.assertEqual(events, ["approval"])

    def test_non_tty_skips_the_notice_and_lets_the_mode_decide(self) -> None:
        prompter = run_agent._notifying_prompter(self.notifier)
        with (
            mock.patch.object(run_agent, "prompt_approval", return_value="unavailable") as approval,
            mock.patch.object(run_agent.prompt_io, "can_ask", return_value=False),
        ):
            result = prompter({"risk": "low", "purpose": "p"}, 30)
        self.assertEqual(result, "unavailable")
        approval.assert_called_once()
        self.assertEqual(self.recorder.sent, [])

    def test_build_toolset_passes_the_prompt_when_a_notifier_exists(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_exec_mode="manual")
        file_tools = FileTools(settings.llm_agent_dir, access_mode=settings.llm_agent_access_mode)
        evidence = EvidenceSink(file_tools.sandbox, ".task/evidence", logical_prefix=".task/")
        captured: dict[str, Any] = {}

        def fake_exec_tools(mode: str, **kwargs: Any) -> ToolSet:
            captured["prompt"] = kwargs.get("prompt")
            return ToolSet()

        with mock.patch.object(run_agent, "exec_tools", side_effect=fake_exec_tools):
            run_agent.build_toolset(settings, file_tools, evidence, notifier=self.notifier)
        self.assertIsNotNone(captured["prompt"])

        captured.clear()
        with mock.patch.object(run_agent, "exec_tools", side_effect=fake_exec_tools):
            run_agent.build_toolset(settings, file_tools, evidence)
        self.assertIsNone(captured["prompt"])


class RecordingNotifyChannel:
    name = "recording"

    def __init__(self) -> None:
        self.sent: list[Any] = []

    def send(self, notification: Any) -> None:
        self.sent.append(notification)

    def close(self, timeout: float = 2.0) -> None:
        pass


if __name__ == "__main__":
    unittest.main()


class RunRecordTotalsTests(unittest.TestCase):
    """The CLI writes the same run-wide totals and journal blocks the web runner does."""

    def test_record_run_totals_sums_usage_and_counts_calls(self) -> None:
        fields: dict[str, Any] = {}
        run_agent._record_run_totals(
            fields,
            [
                RunResult(
                    status=RunStatus.COMPLETED,
                    iterations=3,
                    tool_calls_made=2,
                    usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                ),
                None,
                RunResult(
                    status=RunStatus.COMPLETED,
                    iterations=4,
                    tool_calls_made=5,
                    usage={"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27},
                ),
            ],
        )

        self.assertEqual(
            fields["usage"],
            {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
        )
        self.assertEqual(fields["tool_calls_made"], 7)
        self.assertEqual(fields["iterations"], 4)

    def test_journal_helpers_mirror_answers_and_verdicts(self) -> None:
        entries: list[dict[str, Any]] = []
        run_agent._journal_answer(
            entries.append, RunResult(status=RunStatus.COMPLETED, text="done")
        )
        run_agent._journal_verdict(
            entries.append,
            [
                ("review", RunResult(status=RunStatus.COMPLETED, text="all verified")),
                ("fix-1", RunResult(status=RunStatus.COMPLETED, text="")),
                ("reconcile", RunResult(status=RunStatus.COMPLETED, text="reconciled")),
            ],
        )

        self.assertEqual(entries[0], {"role": "assistant", "content": "done"})
        self.assertEqual(
            entries[1]["meta"],
            {"kind": "task_review", "label": "review", "scope": "task_reviewer"},
        )
        # An empty answer is skipped; a reconcile keeps its own kind without reviewer scope.
        self.assertEqual(entries[2]["meta"], {"kind": "reconcile", "label": "reconcile"})
        self.assertEqual(len(entries), 3)


class CancelWiringTests(unittest.TestCase):
    """The run's cancel scope reaches exec, jobs and the nested sub-agents."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _evidence(self, settings: Settings) -> tuple[FileTools, EvidenceSink]:
        files = FileTools(settings.llm_agent_dir, task_root=self.agent_dir / "task")
        assert files.task_sandbox is not None
        return files, EvidenceSink(files.task_sandbox, settings.llm_agent_evidence_dir)

    def test_build_toolset_binds_the_scope_into_exec_and_jobs(self) -> None:
        settings = _settings(
            llm_agent_dir=self.agent_dir, llm_agent_exec_mode="dangerous"
        )
        files, evidence = self._evidence(settings)
        scope = CancelScope()
        runtime = self.agent_dir / "tasks" / "t" / "runtime"

        with mock.patch.object(run_agent, "exec_tools", return_value=ToolSet()) as exec:
            run_agent.build_toolset(
                settings,
                files,
                evidence,
                goal="goal",
                runtime_root=runtime,
                cancel=scope,
            )

        self.assertIs(exec.call_args.kwargs["cancel"], scope)
        registry = exec.call_args.kwargs["jobs"]
        self.assertIsNotNone(registry)
        self.assertIs(registry._cancel, scope)  # noqa: SLF001

    def test_the_investigator_runner_gets_a_stop_control_from_the_scope(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_tool_disabled="")
        files, evidence = self._evidence(settings)
        store = MemoryStore(PathSandbox(self.agent_dir), "memory")
        scope = CancelScope()
        seen: dict[str, Any] = {}

        def fake_investigator(settings: Any, files: Any, evidence: Any, **kwargs: Any) -> Any:
            seen.update(kwargs)
            return lambda prompt: RunResult(status=RunStatus.COMPLETED, text="ok")

        with mock.patch.object(run_agent, "_investigator", side_effect=fake_investigator):
            run_agent.build_toolset(
                settings, files, evidence, goal="goal", memory_store=store, cancel=scope
            )

        control = seen.get("control")
        self.assertTrue(callable(control))
        self.assertIsNone(control())
        scope.cancel()
        self.assertEqual(control().action, "stop")

    def test_the_first_interrupt_cancels_the_scope_and_the_second_raises(self) -> None:
        before = signal.getsignal(signal.SIGINT)
        scope = CancelScope()

        with run_agent._interrupt_as_stop(scope):
            handler = signal.getsignal(signal.SIGINT)
            self.assertIsNot(handler, before)
            handler(signal.SIGINT, None)
            self.assertTrue(scope.cancelled)
            with self.assertRaises(KeyboardInterrupt):
                handler(signal.SIGINT, None)

        self.assertIs(signal.getsignal(signal.SIGINT), before)

    def test_the_cli_goal_run_passes_the_scope_to_the_session_and_planner(self) -> None:
        scope = CancelScope()
        plan = planner.Plan(path=".task/plans/plan-x.md", text="## Steps\n- [ ] one\n")
        plan_run = RunResult(status=RunStatus.COMPLETED, text="# plan", elapsed_ms=1.0)
        with (
            mock.patch.object(run_agent, "build_session") as build,
            mock.patch.object(run_agent, "_turn", side_effect=lambda s, t, **k: plan_run),
            mock.patch.object(run_agent, "_plan_phase", return_value=(plan_run, plan)) as phase,
            mock.patch.object(run_agent, "_global_memory", return_value=None),
            mock.patch.object(run_agent, "_skills", return_value=None),
            mock.patch.object(run_agent, "_record_plan_summary"),
            redirect_stdout(io.StringIO()),
        ):
            run_agent._run_goal(
                _settings(
                    llm_agent_dir=self.agent_dir,
                    llm_agent_goal="build it",
                    llm_agent_plan_mode="auto",
                    llm_agent_task_reviewer_mode="off",
                ),
                {},
                cancel=scope,
            )

        self.assertIs(phase.call_args.kwargs["cancel"], scope)
        self.assertTrue(callable(phase.call_args.kwargs["control"]))
        self.assertIs(build.call_args.kwargs["cancel"], scope)
        self.assertTrue(callable(build.call_args.kwargs["control"]))
