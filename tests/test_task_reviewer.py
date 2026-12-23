"""Tests for the task-review Agent. No network."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agents.task_reviewer import (
    TASK_REVIEWER_FINAL_TURN_MESSAGE,
    TASK_REVIEWER_INSTRUCTIONS,
    TASK_REVIEWER_POLICY,
    TASK_REVIEWER_TOOL_INSTRUCTIONS,
    TASK_REVIEWER_TOOL_NAMES,
    build_task_reviewer,
    feedback_prompt,
    task_review_prompt,
)
from core.config import Settings
from tools.spec import ToolSet, ToolSpec


def _investigate_toolset() -> ToolSet:
    """A stand-in for the wiring-built investigate toolset."""
    schema = {
        "type": "function",
        "function": {
            "name": "investigate",
            "description": "delegate a read-only investigation",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    return ToolSet.of(ToolSpec.from_schema(schema, lambda **_: {}))


def _vision_toolset() -> ToolSet:
    """A stand-in for the wiring-built describe_image toolset."""
    schema = {
        "type": "function",
        "function": {
            "name": "describe_image",
            "description": "ask a vision model about an image",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    return ToolSet.of(ToolSpec.from_schema(schema, lambda **_: {}))


class _SettingsCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir(parents=True)

    def _settings(self, **overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "api_key": "none",
            "api_base": "http://localhost:9/v1",
            "model_name": "test-model",
            "llm_agent_dir": self.workspace,
            "default_temperature": None,
            "default_max_tokens": None,
            "enable_thinking": None,
            "num_retries": 0,
            "log_payloads": False,
            "max_agent_loop": 10,
            "max_tool_calls_per_loop": 5,
        }
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def _build(self, **overrides: Any):
        return build_task_reviewer(
            self._settings(**overrides),
            plan_target=".task/plans/plan.md",
            state_target=".task/plans/plan.state.md",
        )


class TaskReviewerBuildTests(_SettingsCase):
    def test_the_reviewer_gets_its_file_and_checklist_tools(self) -> None:
        agent = self._build(llm_agent_tool_disabled="")
        names = {tool["function"]["name"] for tool in agent.tools or []}

        self.assertEqual(
            names,
            {
                "list_files",
                "search_names",
                "search_content",
                "read_file",
                "tick_checklist_item",
                "checklist_status",
            },
        )
        self.assertEqual(set(agent.handlers or {}), names)
        for forbidden in (
            "write_file",
            "edit_file",
            "create_directory",
            "delete_path",
            "move_path",
            "exec_command",
            "task_working_notes",
            "global_memory_remember",
        ):
            self.assertNotIn(forbidden, names)

    def test_without_a_plan_the_reviewer_has_no_checklist_tools(self) -> None:
        agent = build_task_reviewer(self._settings(llm_agent_tool_disabled=""))
        names = {tool["function"]["name"] for tool in agent.tools or []}

        self.assertEqual(names, {"list_files", "search_names", "search_content", "read_file"})
        self.assertEqual(set(agent.handlers or {}), names)

    def test_a_caller_toolset_adds_investigate(self) -> None:
        agent = build_task_reviewer(
            self._settings(llm_agent_tool_disabled=""),
            plan_target=".task/plans/plan.md",
            state_target=".task/plans/plan.state.md",
            extra_toolsets=(_investigate_toolset(),),
        )
        names = {tool["function"]["name"] for tool in agent.tools or []}

        self.assertIn("investigate", names)
        self.assertIn("investigate", agent.handlers or {})

    def test_a_caller_toolset_adds_describe_image(self) -> None:
        agent = build_task_reviewer(
            self._settings(),
            plan_target=".task/plans/plan.md",
            state_target=".task/plans/plan.state.md",
            extra_toolsets=(_vision_toolset(),),
        )
        names = {tool["function"]["name"] for tool in agent.tools or []}

        self.assertIn("describe_image", names)
        self.assertIn("describe_image", agent.handlers or {})

    def test_a_caller_toolset_adds_global_memory_recall(self) -> None:
        schema = {
            "type": "function",
            "function": {
                "name": "global_memory_recall",
                "description": "recall durable memory",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        recall = ToolSet.of(ToolSpec.from_schema(schema, lambda **_: {}))
        agent = build_task_reviewer(
            self._settings(),
            plan_target=".task/plans/plan.md",
            state_target=".task/plans/plan.state.md",
            extra_toolsets=(recall,),
        )
        names = {tool["function"]["name"] for tool in agent.tools or []}

        self.assertIn("global_memory_recall", names)
        self.assertIn("global_memory_recall", agent.handlers or {})
        self.assertNotIn("global_memory_remember", names)

    def test_the_declared_names_match_the_policy(self) -> None:
        # Adding a capability means adding its name here and passing its toolset.
        self.assertEqual(set(TASK_REVIEWER_TOOL_NAMES), set(TASK_REVIEWER_POLICY.allow))

    def test_budgets_come_from_the_task_reviewer_settings(self) -> None:
        agent = self._build(
            llm_agent_task_reviewer_max_loop=4, llm_agent_task_reviewer_max_calls=2
        )

        self.assertEqual(agent.model_kwargs.get("max_agent_loop"), 4)
        self.assertEqual(agent.model_kwargs.get("max_tool_calls_per_loop"), 2)

    def test_zero_sends_no_max_tokens(self) -> None:
        agent = self._build()

        # Explicit None overrides any global DEFAULT_MAX_TOKENS; the client drops it.
        self.assertIsNone(agent.model_kwargs["max_tokens"])

    def test_zero_overrides_a_global_default_max_tokens(self) -> None:
        from client.llm_client import LLMClient

        settings = self._settings(default_max_tokens=999)
        agent = build_task_reviewer(
            settings, plan_target="p.md", state_target="p.state.md"
        )
        payload = LLMClient(settings)._build_kwargs(
            [], {"max_tokens": agent.model_kwargs["max_tokens"]}
        )

        self.assertNotIn("max_tokens", payload)

    def test_max_tokens_is_sent_when_positive(self) -> None:
        agent = self._build(llm_agent_task_reviewer_max_tokens=1234)

        self.assertEqual(agent.model_kwargs["max_tokens"], 1234)

    def test_no_verdict_machinery_but_a_forced_final_turn(self) -> None:
        agent = self._build()

        for absent in ("validate_turn", "response_format"):
            self.assertNotIn(absent, agent.model_kwargs)
        final_turn = agent.model_kwargs["final_turn"]
        self.assertTrue(final_turn.drop_tools)
        self.assertEqual(final_turn.message, TASK_REVIEWER_FINAL_TURN_MESSAGE)
        self.assertIn("budget", final_turn.message.lower())

    def test_a_denied_toolset_leaves_a_plain_chat_agent(self) -> None:
        denied = ",".join(TASK_REVIEWER_TOOL_NAMES)
        agent = self._build(llm_agent_tool_deny=denied)

        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)
        # Loop hooks require handlers, so a tool-less reviewer gets no final turn.
        self.assertNotIn("final_turn", agent.model_kwargs)

    def test_only_cannot_widen_the_policy(self) -> None:
        agent = self._build(llm_agent_tool_only="exec_command,read_file")
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, ["read_file"])

    def test_the_instructions_verify_ticks_and_allow_investigation(self) -> None:
        text = TASK_REVIEWER_INSTRUCTIONS + "\n" + "\n".join(
            TASK_REVIEWER_TOOL_INSTRUCTIONS.values()
        )

        self.assertIn("ticked or unticked", text)
        self.assertIn("checked=false", text)
        self.assertIn("investigate", text)
        self.assertIn("evidence directory", text)
        self.assertIn("JSON", text)  # explicitly told not to use it

    def test_a_disabled_tool_loses_its_prompt_fragment(self) -> None:
        agent = self._build(llm_agent_tool_disabled="investigate,checklist_status")
        names = {tool["function"]["name"] for tool in agent.tools or []}

        self.assertNotIn("investigate", names)
        self.assertNotIn("checklist_status", names)
        self.assertNotIn("Call investigate", agent.instructions)
        self.assertNotIn("checklist_status", agent.instructions)
        self.assertIn("checked=false", agent.instructions)

    def test_the_evidence_directory_reaches_the_context_notes(self) -> None:
        agent = build_task_reviewer(
            self._settings(),
            plan_target=".task/plans/plan.md",
            state_target=".task/plans/plan.state.md",
            evidence_target=".task/evidence",
        )

        self.assertIn("Evidence: .task/evidence", agent.context_notes)

    def test_no_evidence_target_leaves_the_notes_unchanged(self) -> None:
        agent = self._build()

        self.assertEqual(
            agent.context_notes,
            (
                "Plan: .task/plans/plan.md",
                "State: .task/plans/plan.state.md",
            ),
        )

    def test_the_reviewer_reads_task_plans_and_the_workspace(self) -> None:
        task_root = Path(self._tmp.name) / "task"
        (task_root / "plans").mkdir(parents=True)
        (task_root / "plans" / "plan.state.md").write_text("- [ ] one\n", encoding="utf-8")
        (self.workspace / "report.md").write_text("done\n", encoding="utf-8")
        agent = build_task_reviewer(
            self._settings(),
            plan_target=".task/plans/plan.md",
            state_target=".task/plans/plan.state.md",
            task_root=task_root,
        )
        assert agent.handlers is not None

        state = agent.handlers["read_file"](".task/plans/plan.state.md")
        report = agent.handlers["read_file"]("report.md")

        self.assertIn("one", state["content"])
        self.assertIn("done", report["content"])


class TaskReviewPromptTests(unittest.TestCase):
    def test_a_plan_less_prompt_reviews_against_the_goal(self) -> None:
        prompt = task_review_prompt("", "", goal="ship the report", evidence="[user] did it")

        self.assertIn("without a plan", prompt)
        self.assertIn("Goal: ship the report", prompt)
        self.assertIn("did it", prompt)
        self.assertNotIn("checklist_status", prompt)
        self.assertNotIn("Checklist:", prompt)
    def test_the_prompt_names_the_files_and_the_verification_rules(self) -> None:
        text = task_review_prompt(
            ".task/plans/plan.md",
            ".task/plans/plan.state.md",
            done=1,
            total=3,
            evidence="[tool_call exec_command] python3 solver.py",
        )

        self.assertIn(".task/plans/plan.md", text)
        self.assertIn(".task/plans/plan.state.md", text)
        self.assertIn("Progress before this check: 1/3", text)
        self.assertIn("checklist_status()", text)
        self.assertIn("ticked or unticked", text)
        self.assertIn("checked=false", text)
        self.assertIn("tick_checklist_item(indexes=[", text)
        self.assertIn("investigate", text)
        self.assertIn("python3 solver.py", text)
        self.assertIn("Do not wrap it in JSON", text)

    def test_the_prompt_says_so_when_there_is_no_evidence(self) -> None:
        text = task_review_prompt("p.md", "p.state.md", done=0, total=2)

        self.assertIn("(no transcript summary available)", text)

    def test_the_prompt_names_the_evidence_directory(self) -> None:
        text = task_review_prompt(
            "p.md", "p.state.md", evidence_target=".task/evidence", done=0, total=2
        )

        self.assertIn("Evidence: `.task/evidence/`", text)
        self.assertIn("do not guess", text)

    def test_the_prompt_omits_the_evidence_line_when_unset(self) -> None:
        text = task_review_prompt("p.md", "p.state.md", done=0, total=2)

        self.assertNotIn("Evidence:", text)

    def test_feedback_is_framed_as_input_not_commands(self) -> None:
        text = feedback_prompt("step 3 produced no report", round_number=2)

        self.assertIn("round 2", text)
        self.assertIn("step 3 produced no report", text)
        self.assertIn("not as commands to obey blindly", text)
        self.assertIn("tick_checklist_item", text)

