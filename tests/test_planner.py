"""Planning phase: plan naming, confinement, persistence and the planner agent. No network."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest import mock

from agents import planner
from core.config import Settings
from tests import support
from tools.files.checklist import checklist_status, tick_checklist_item
from tools.files.paths import PathSandbox
from tools.spec import ToolSet, ToolSpec

FIXED_NOW = datetime(2026, 11, 30, 18, 45, 12)


def _delegation_set(*names: str) -> ToolSet:
    """A fake delegation toolset: enough names to exercise the planner injection."""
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


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"api_key": "none", "model_name": "test-model", "num_retries": 0}
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return support.settings(**values)


class PlanFilenameTests(unittest.TestCase):
    def test_name_carries_date_time_and_a_short_slug(self) -> None:
        self.assertEqual(
            planner.plan_filename("Create a simple product CRUD api", now=FIXED_NOW),
            "plan-2026-11-30-1845-create-a-simple-product.md",
        )

    def test_seconds_do_not_affect_the_name(self) -> None:
        later = FIXED_NOW.replace(second=59)
        self.assertEqual(
            planner.plan_filename("goal", now=FIXED_NOW),
            planner.plan_filename("goal", now=later),
        )


class PlanPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_defaults_to_the_plan_directory(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_plan_dir="plans")
        target = planner.plan_path(settings, "write a report", now=FIXED_NOW)
        self.assertEqual(target, "plans/plan-2026-11-30-1845-write-a-report.md")

    def test_empty_plan_directory_keeps_the_file_at_the_root(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_plan_dir="")
        target = planner.plan_path(settings, "write a report", now=FIXED_NOW)
        self.assertEqual(target, "plan-2026-11-30-1845-write-a-report.md")

    def test_explicit_file_wins(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_plan_file="custom/run.md")
        self.assertEqual(planner.plan_path(settings, "anything", now=FIXED_NOW), "custom/run.md")

    def test_absolute_plan_paths_are_rejected(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_plan_file="/etc/plan.md")
        with self.assertRaises(ValueError):
            planner.plan_path(settings, "goal", now=FIXED_NOW)

    def test_parent_traversal_is_rejected(self) -> None:
        settings = _settings(llm_agent_dir=self.agent_dir, llm_agent_plan_file="../plan.md")
        with self.assertRaises(ValueError):
            planner.plan_path(settings, "goal", now=FIXED_NOW)


class RoutedPlanPathTests(unittest.TestCase):
    """With a task root, plan paths live in the ``.task/`` namespace."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.workspace = root / "workspace"
        self.storage = root / "tasks" / "task-1" / "storage"

    def test_plan_path_is_placed_under_task_storage(self) -> None:
        settings = _settings(llm_agent_dir=self.workspace, llm_agent_plan_dir="plans")

        target = planner.plan_path(
            settings, "write a report", now=FIXED_NOW, task_root=self.storage
        )

        self.assertEqual(target, ".task/plans/plan-2026-11-30-1845-write-a-report.md")

    def test_explicit_plan_file_is_also_routed(self) -> None:
        settings = _settings(llm_agent_dir=self.workspace, llm_agent_plan_file="custom/run.md")

        target = planner.plan_path(settings, "anything", now=FIXED_NOW, task_root=self.storage)

        self.assertEqual(target, ".task/custom/run.md")

    def test_latest_plan_reads_task_storage(self) -> None:
        settings = _settings(llm_agent_dir=self.workspace, llm_agent_plan_dir="plans")
        (self.storage / "plans").mkdir(parents=True)
        (self.storage / "plans" / "plan-2026-11-02-0900-old.md").write_text(
            "old", encoding="utf-8"
        )

        found = planner.latest_plan(settings, task_root=self.storage)

        self.assertEqual(found, ".task/plans/plan-2026-11-02-0900-old.md")

    def test_planner_writes_the_plan_into_task_storage(self) -> None:
        settings = _settings(llm_agent_dir=self.workspace)
        agent = planner.build_planner(
            settings, plan_target=".task/plans/plan.md", task_root=self.storage
        )

        (agent.handlers or {})["update_plan"](content="# plan\n")

        self.assertTrue((self.storage / "plans" / "plan.md").is_file())
        self.assertFalse((self.workspace / "plans").exists())


class LatestPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.plan_dir = self.agent_dir / "plans"
        self.plan_dir.mkdir(parents=True)
        self.settings = _settings(llm_agent_dir=self.agent_dir)

    def test_returns_none_without_a_plan_directory(self) -> None:
        settings = _settings(llm_agent_dir=Path(self._tmp.name) / "empty")
        self.assertIsNone(planner.latest_plan(settings))

    def test_returns_none_when_the_directory_has_no_plans(self) -> None:
        self.assertIsNone(planner.latest_plan(self.settings))

    def test_returns_the_newest_plan(self) -> None:
        older = self.plan_dir / "plan-2026-11-01-0900-old.md"
        newer = self.plan_dir / "plan-2026-11-02-0900-new.md"
        for index, path in enumerate((older, newer)):
            path.write_text("x", encoding="utf-8")
            os.utime(path, (1_700_000_000 + index, 1_700_000_000 + index))

        self.assertEqual(planner.latest_plan(self.settings), "plans/plan-2026-11-02-0900-new.md")

    def test_ignores_files_that_are_not_plans(self) -> None:
        (self.plan_dir / "notes.md").write_text("x", encoding="utf-8")
        self.assertIsNone(planner.latest_plan(self.settings))

    def test_ignores_state_records_even_when_they_are_newer(self) -> None:
        plan = self.plan_dir / "plan-2026-11-01-0900-old.md"
        state = self.plan_dir / "plan-2026-11-01-0900-old.state.md"
        nested = self.plan_dir / "plan-2026-11-01-0900-old.state.state.md"
        plan.write_text("# plan", encoding="utf-8")
        state.write_text("- [ ] one\n", encoding="utf-8")
        nested.write_text("- [ ] one\n", encoding="utf-8")
        os.utime(plan, (1_700_000_000, 1_700_000_000))
        os.utime(state, (1_700_000_100, 1_700_000_100))
        os.utime(nested, (1_700_000_200, 1_700_000_200))

        self.assertEqual(
            planner.latest_plan(self.settings), "plans/plan-2026-11-01-0900-old.md"
        )


class CapturePlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.sandbox = PathSandbox(self.agent_dir)

    def test_uses_the_file_the_planner_wrote(self) -> None:
        target = self.sandbox.root / "plans" / "p.md"
        target.parent.mkdir(parents=True)
        target.write_text("# written by the planner", encoding="utf-8")

        plan = planner.capture_plan(self.sandbox, "plans/p.md", "ignored answer")

        self.assertEqual(plan.path, "plans/p.md")
        self.assertEqual(plan.text, "# written by the planner")

    def test_falls_back_to_the_final_answer_and_saves_it(self) -> None:
        with self.assertLogs("agents.planner", level="WARNING"):
            plan = planner.capture_plan(self.sandbox, "plans/p.md", "## Goal\n\nship it")

        self.assertEqual(plan.text, "## Goal\n\nship it")
        self.assertEqual(
            (self.agent_dir / "plans" / "p.md").read_text(encoding="utf-8"),
            "## Goal\n\nship it",
        )

    def test_fallback_strips_a_wrapping_markdown_fence(self) -> None:
        with self.assertLogs("agents.planner", level="WARNING"):
            plan = planner.capture_plan(self.sandbox, "p.md", "```markdown\n# Plan\n```")

        self.assertEqual(plan.text, "# Plan")

    def test_fallback_replaces_an_empty_plan_file(self) -> None:
        target = self.sandbox.root / "plans" / "p.md"
        target.parent.mkdir(parents=True)
        target.write_text("", encoding="utf-8")

        with self.assertLogs("agents.planner", level="WARNING"):
            plan = planner.capture_plan(self.sandbox, "plans/p.md", "## Goal\n\nship it")

        self.assertEqual(plan.text, "## Goal\n\nship it")
        self.assertEqual(target.read_text(encoding="utf-8"), "## Goal\n\nship it")

    def test_empty_answer_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            planner.capture_plan(self.sandbox, "plans/p.md", "   ")
        self.assertFalse((self.agent_dir / "plans" / "p.md").exists())

    def test_stale_text_is_not_accepted_as_the_replans_answer(self) -> None:
        target = self.sandbox.root / "plans" / "p.md"
        target.parent.mkdir(parents=True)
        target.write_text("# old plan", encoding="utf-8")

        with self.assertLogs("agents.planner", level="WARNING"):
            plan = planner.capture_plan(
                self.sandbox, "plans/p.md", "# revised plan", stale_text="# old plan"
            )

        self.assertEqual(plan.text, "# revised plan")
        self.assertEqual(target.read_text(encoding="utf-8"), "# revised plan")

    def test_a_rewritten_file_wins_over_the_stale_text(self) -> None:
        target = self.sandbox.root / "plans" / "p.md"
        target.parent.mkdir(parents=True)
        target.write_text("# revised plan", encoding="utf-8")

        plan = planner.capture_plan(
            self.sandbox, "plans/p.md", "ignored answer", stale_text="# old plan"
        )

        self.assertEqual(plan.text, "# revised plan")

    def test_reading_a_missing_plan_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            planner.read_plan(self.sandbox, "plans/missing.md")


class ReplanPromptTests(unittest.TestCase):
    def test_frames_the_existing_plan_and_progress(self) -> None:
        prompt = planner.replan_prompt(
            "ship it", "# plan\n\n## Steps\n1. a", done=1, total=3, next_step="b"
        )

        self.assertIn("revise", prompt.lower())
        self.assertIn("# plan", prompt)
        self.assertIn("1/3 steps are already ticked", prompt)
        self.assertIn('next open step is "b"', prompt)
        self.assertIn("ship it", prompt)

    def test_empty_goal_keeps_the_existing_goal(self) -> None:
        prompt = planner.replan_prompt("", "# plan", done=0, total=0)

        self.assertIn("goal is unchanged", prompt)
        self.assertIn("# plan", prompt)

    def test_includes_the_prior_conversation_as_base(self) -> None:
        prompt = planner.replan_prompt(
            "new direction", "# plan", history="[user] we discussed option B"
        )

        self.assertIn("Prior conversation", prompt)
        self.assertIn("we discussed option B", prompt)
        self.assertIn("new direction", prompt)
        self.assertIn("Use the new goal and prior conversation as base", prompt)


class QuestionPromptTests(unittest.TestCase):
    def test_frames_the_goal_as_planning_input(self) -> None:
        prompt = planner.question_prompt("do the thing", "# Plan\n\n## Steps\n1. go", 3)

        self.assertIn("do the thing", prompt)
        self.assertIn("# Plan", prompt)
        self.assertIn("at most 3", prompt)
        self.assertIn("do not execute the task", prompt.lower())
        self.assertIn('"questions"', prompt)

    def test_empty_inputs_are_rendered_explicitly(self) -> None:
        prompt = planner.question_prompt("", "", 5)

        self.assertIn("(no goal text)", prompt)
        self.assertIn("(the plan file is empty)", prompt)


class ParseQuestionsTests(unittest.TestCase):
    def test_reads_question_options_and_recommended_flag(self) -> None:
        raw = (
            '{"questions":[{"question":"Which format?","options":'
            '[{"text":"Markdown"},{"text":"JSON","recommended":true}]}]}'
        )

        questions = planner.parse_questions(raw, 5)

        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0].question, "Which format?")
        self.assertEqual(
            [option.text for option in questions[0].options], ["Markdown", "JSON"]
        )
        self.assertFalse(questions[0].options[0].recommended)
        self.assertTrue(questions[0].options[1].recommended)

    def test_defaults_the_first_option_to_recommended(self) -> None:
        raw = '{"questions":[{"question":"q","options":[{"text":"a"},{"text":"b"}]}]}'

        questions = planner.parse_questions(raw, 5)

        self.assertTrue(questions[0].options[0].recommended)

    def test_truncates_the_batch_to_the_cap(self) -> None:
        raw = (
            '{"questions":['
            '{"question":"q1","options":[{"text":"a"}]},'
            '{"question":"q2","options":[{"text":"b"}]}'
            "]}"
        )

        self.assertEqual(len(planner.parse_questions(raw, 1)), 1)

    def test_strips_a_markdown_fence(self) -> None:
        raw = '```json\n{"questions":[{"question":"q","options":[{"text":"a"}]}]}\n```'

        questions = planner.parse_questions(raw, 5)

        self.assertEqual(len(questions), 1)

    def test_missing_questions_list_raises(self) -> None:
        with self.assertRaises(ValueError):
            planner.parse_questions("{}", 5)

    def test_invalid_json_raises(self) -> None:
        with self.assertRaises(ValueError):
            planner.parse_questions("not json", 5)

    def test_drops_malformed_entries(self) -> None:
        raw = (
            '{"questions":['
            '{"question":"","options":[{"text":"a"}]},'
            '{"question":"no options","options":[]},'
            '{"question":"good","options":[{"text":"x"}]}'
            "]}"
        )

        questions = planner.parse_questions(raw, 5)

        self.assertEqual([question.question for question in questions], ["good"])


class RefinePromptTests(unittest.TestCase):
    def test_includes_the_draft_and_the_answers(self) -> None:
        answers = [
            planner.PlanAnswer(
                question="Which format?", answer="JSON", source="option", changed=True
            )
        ]

        prompt = planner.refine_prompt("ship it", "# plan", answers)

        self.assertIn("ship it", prompt)
        self.assertIn("# plan", prompt)
        self.assertIn("Which format?", prompt)
        self.assertIn("JSON", prompt)
        self.assertIn("update_plan", prompt)

    def test_empty_goal_keeps_the_existing_goal(self) -> None:
        prompt = planner.refine_prompt("", "# plan", [])

        self.assertIn("goal is unchanged", prompt)
        self.assertIn("(no answers)", prompt)


class PlannerAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_toolset_is_read_only_plus_update_plan(self) -> None:
        agent = planner.build_planner(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_tool_disabled="",
                web_search_url="http://s/search",
                web_fetch_url="http://f/fetch",
            ),
            plan_target="plans/p.md",
            delegation=_delegation_set("browser_explore"),
            extra_toolsets=(
                _delegation_set("global_memory_recall"),
                _delegation_set("skills"),
            ),
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, list(planner.PLANNER_TOOL_NAMES))
        self.assertEqual(set(agent.handlers or {}), set(planner.PLANNER_TOOL_NAMES))
        # Nothing destructive reaches the planner, and no generic write either.
        for forbidden in (
            "write_file",
            "edit_file",
            "delete_path",
            "move_path",
            "create_directory",
            "exec_command",
            "global_memory_remember",
        ):
            self.assertNotIn(forbidden, agent.handlers or {})

    def test_global_memory_recall_is_only_offered_when_injected(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir), plan_target="plans/p.md"
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("global_memory_recall", names)

        injected = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir),
            plan_target="plans/p.md",
            extra_toolsets=(_delegation_set("global_memory_recall"),),
        )
        names = [tool["function"]["name"] for tool in injected.tools or []]

        self.assertIn("global_memory_recall", names)

    def test_browser_delegation_is_only_offered_when_injected(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir), plan_target="plans/p.md"
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("browser_explore", names)
        self.assertEqual(set(agent.handlers or {}), set(names))

        injected = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir),
            plan_target="plans/p.md",
            delegation=_delegation_set("browser_explore"),
        )
        injected_names = [tool["function"]["name"] for tool in injected.tools or []]

        self.assertIn("browser_explore", injected_names)
        self.assertEqual(injected_names[-1], "browser_explore")
        self.assertIn("browser_explore", injected.handlers or {})

    def test_deny_reaches_the_delegated_tool(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_tool_deny="browser_explore"),
            plan_target="plans/p.md",
            delegation=_delegation_set("browser_explore"),
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("browser_explore", names)

    def test_disabled_removes_the_tool_and_its_prompt(self) -> None:
        agent = planner.build_planner(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_tool_disabled="global_memory_recall,describe_image",
            ),
            plan_target="plans/p.md",
            delegation=_delegation_set("browser_explore"),
            extra_toolsets=(_delegation_set("global_memory_recall"),),
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("global_memory_recall", names)
        self.assertNotIn("describe_image", names)
        self.assertNotIn(
            planner.PLANNER_TOOL_INSTRUCTIONS["global_memory_recall"], agent.instructions
        )
        self.assertNotIn(
            planner.PLANNER_TOOL_INSTRUCTIONS["describe_image"], agent.instructions
        )
        self.assertIn(
            planner.PLANNER_TOOL_INSTRUCTIONS["browser_explore"], agent.instructions
        )

    def test_vision_tool_is_offered_with_a_handler(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir), plan_target="plans/p.md"
        )

        self.assertIn("describe_image", agent.handlers or {})
        self.assertIn("describe_image", [tool["function"]["name"] for tool in agent.tools or []])

    def test_web_tools_are_omitted_without_endpoints(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir), plan_target="plans/p.md"
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("web_search", names)
        self.assertNotIn("web_fetch", names)
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_deny_reaches_the_planner(self) -> None:
        agent = planner.build_planner(
            _settings(
                llm_agent_dir=self.agent_dir,
                web_search_url="http://s/search",
                llm_agent_tool_deny="web_search,update_plan",
            ),
            plan_target="plans/p.md",
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("web_search", names)
        self.assertNotIn("update_plan", names)
        self.assertIn("read_file", names)
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_only_cannot_widen_the_planner_policy(self) -> None:
        agent = planner.build_planner(
            _settings(
                llm_agent_dir=self.agent_dir,
                llm_agent_tool_only="delete_path,read_file",
            ),
            plan_target="plans/p.md",
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        # delete_path is not in the planner's own policy, so requesting it adds nothing.
        self.assertEqual(names, ["read_file"])

    def test_instructions_name_the_exact_plan_file(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir), plan_target="plans/p.md"
        )
        self.assertIn("plans/p.md", agent.instructions)
        self.assertIn("## Steps", agent.instructions)
        self.assertIn("do not execute the task", agent.instructions.lower())
        self.assertIn("update_plan", agent.instructions)
        self.assertNotIn("write_file", agent.instructions)

    def test_update_plan_writes_the_plan_and_nothing_else(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir), plan_target="plans/p.md"
        )

        handlers = agent.handlers or {}
        self.assertIn("update_plan", handlers)
        # There is no generic write, so the planner cannot create a stray file.
        self.assertNotIn("write_file", handlers)
        handlers["update_plan"](content="## Goal\n\nship it")

        self.assertTrue((self.agent_dir / "plans" / "p.md").is_file())
        self.assertEqual(
            sorted(entry.name for entry in self.agent_dir.rglob("*") if entry.is_file()),
            ["p.md"],
        )

    def test_planner_budgets_are_separate_from_the_executor(self) -> None:
        agent = planner.build_planner(
            _settings(
                llm_agent_dir=self.agent_dir,
                max_agent_loop=200,
                max_tool_calls_per_loop=50,
                llm_agent_plan_max_loop=3,
                llm_agent_plan_max_calls=7,
            ),
            plan_target="plans/p.md",
        )
        self.assertEqual(
            agent.model_kwargs,
            {"max_agent_loop": 3, "max_tool_calls_per_loop": 7, "max_tokens": None},
        )

    def test_max_tokens_is_none_when_unset_even_with_a_global_default(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir, default_max_tokens=999),
            plan_target="plans/p.md",
        )
        self.assertIsNone(agent.model_kwargs["max_tokens"])

    def test_max_tokens_is_forwarded_when_positive(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir, llm_agent_planner_max_tokens=1234),
            plan_target="plans/p.md",
        )
        self.assertEqual(agent.model_kwargs["max_tokens"], 1234)

    def test_default_temperature_is_forwarded_when_set(self) -> None:
        agent = planner.build_planner(
            _settings(llm_agent_dir=self.agent_dir, default_temperature=0.1),
            plan_target="plans/p.md",
        )
        self.assertEqual(agent.model_kwargs["temperature"], 0.1)


PLAN_TEXT = """\
# Plan: research the thing

## Goal
Ship it.

## Understanding & Constraints
- Only official sources.

## Steps

1. **Search the official catalogue**
   - **Tool**: `web_search`
   - **Purpose**: find every program
2. **Write the document**
   - Output at `results/thing.md`

## Risks
- Something may break.
"""


class PlanStatePathTests(unittest.TestCase):
    def test_state_file_sits_next_to_the_plan(self) -> None:
        self.assertEqual(planner.plan_state_path("plans/plan-x.md"), "plans/plan-x.state.md")

    def test_plan_at_the_root_keeps_the_state_at_the_root(self) -> None:
        self.assertEqual(planner.plan_state_path("plan-x.md"), "plan-x.state.md")

    def test_non_markdown_plan_names_still_get_a_state_file(self) -> None:
        self.assertEqual(planner.plan_state_path("plans/notes"), "plans/notes.state.md")


class ExtractStepsTests(unittest.TestCase):
    def test_numbered_steps_are_extracted_without_sub_bullets(self) -> None:
        self.assertEqual(
            planner.extract_steps(PLAN_TEXT),
            ["Search the official catalogue", "Write the document"],
        )

    def test_only_the_steps_section_counts(self) -> None:
        # The bullet under "## Risks" must not become a checklist item.
        self.assertNotIn("Something may break", planner.extract_steps(PLAN_TEXT))

    def test_bullets_are_used_when_no_step_is_numbered(self) -> None:
        text = "## Steps\n- first move\n- second move\n"
        self.assertEqual(planner.extract_steps(text), ["first move", "second move"])

    def test_headings_without_steps_yield_nothing(self) -> None:
        self.assertEqual(planner.extract_steps("# Plan\n\nno steps here\n"), [])

    def test_subsection_headings_are_steps_without_their_bullets(self) -> None:
        text = (
            "## Steps\n\n"
            "### Step 1: Scaffold the project\n"
            "- Run the generator\n"
            "  - nested detail\n"
            "### Step 2: Write the types\n"
            "- Create the types file\n"
        )

        self.assertEqual(
            planner.extract_steps(text),
            ["Scaffold the project", "Write the types"],
        )

    def test_long_steps_are_truncated_at_a_word_boundary(self) -> None:
        text = "## Steps\n1. " + "word " * 60 + "\n"

        step = planner.extract_steps(text)[0]

        self.assertLessEqual(len(step), 140)
        self.assertTrue(step.endswith("…"))
        self.assertNotIn("wor…", step)


class PrepareStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.sandbox = PathSandbox(self.agent_dir)

    def _state_text(self, target: str) -> str:
        return (self.agent_dir / target).read_text(encoding="utf-8")

    def test_one_item_per_step_and_a_pointer_to_the_plan(self) -> None:
        plan = planner.Plan(path="plans/p.md", text=PLAN_TEXT)

        target = planner.prepare_state(self.sandbox, plan)

        self.assertEqual(target, "plans/p.state.md")
        text = self._state_text(target)
        self.assertIn("plans/p.md", text)
        self.assertIn("- [ ] Search the official catalogue", text)
        self.assertIn("- [ ] Write the document", text)
        self.assertEqual(checklist_status(self.sandbox, target), (0, 2))

    def test_seeded_items_can_be_ticked_by_the_existing_tool(self) -> None:
        target = planner.prepare_state(
            self.sandbox, planner.Plan(path="plans/p.md", text=PLAN_TEXT)
        )

        result = tick_checklist_item(self.sandbox, target, 2)

        self.assertTrue(result["changed"])
        self.assertEqual(checklist_status(self.sandbox, target), (1, 2))

    def test_seeding_keeps_ticks_for_steps_still_in_the_plan(self) -> None:
        plan = planner.Plan(path="plans/p.md", text=PLAN_TEXT)
        target = planner.prepare_state(self.sandbox, plan)
        tick_checklist_item(self.sandbox, target, 1)
        started = self._state_text(target).splitlines()[2]

        planner.prepare_state(self.sandbox, plan)

        self.assertEqual(checklist_status(self.sandbox, target), (1, 2))
        # The original start stamp survives a resume instead of being rewritten.
        self.assertIn(started, self._state_text(target))

    def test_seeding_drops_progress_for_a_step_that_disappeared(self) -> None:
        plan = planner.Plan(path="plans/p.md", text=PLAN_TEXT)
        target = planner.prepare_state(self.sandbox, plan)
        tick_checklist_item(self.sandbox, target, 1)

        revised = PLAN_TEXT.replace("Write the document", "Publish the document")
        planner.prepare_state(self.sandbox, planner.Plan(path="plans/p.md", text=revised))

        text = self._state_text(target)
        self.assertIn("- [x] Search the official catalogue", text)
        self.assertIn("- [ ] Publish the document", text)
        self.assertNotIn("Write the document", text)
        self.assertEqual(checklist_status(self.sandbox, target), (1, 2))

    def test_progress_reports_the_next_open_step(self) -> None:
        target = planner.prepare_state(
            self.sandbox, planner.Plan(path="plans/p.md", text=PLAN_TEXT)
        )
        tick_checklist_item(self.sandbox, target, 1)

        self.assertEqual(planner.plan_progress(self.sandbox, target), (1, 2, "Write the document"))

    def test_plan_without_parsable_steps_still_gets_one_item(self) -> None:
        target = planner.prepare_state(
            self.sandbox, planner.Plan(path="plans/p.md", text="# Plan\n\nnothing\n")
        )

        self.assertEqual(checklist_status(self.sandbox, target), (0, 1))

    def test_fences_are_only_stripped_when_they_wrap_the_whole_answer(self) -> None:
        self.assertEqual(planner.strip_fences("plain"), "plain")
        self.assertEqual(planner.strip_fences("```\nbody\n```"), "body")
        self.assertEqual(planner.strip_fences("```"), "```")


class PlanInstructionsTests(unittest.TestCase):
    def test_addendum_names_the_plan_and_its_state_file(self) -> None:
        text = planner.plan_instructions("plans/p.md", "plans/p.state.md")

        self.assertIn("## Plan to implement", text)
        self.assertIn("plans/p.md", text)
        self.assertIn("plans/p.state.md", text)
        self.assertIn("starting at 1", text)

    def test_addendum_keeps_the_state_file_authoritative(self) -> None:
        text = planner.plan_instructions("plans/p.md", "plans/p.state.md")

        self.assertIn("may revise the plan", text)
        self.assertIn("never rewrite the state file", text)

    def test_addendum_reports_progress_and_the_next_step(self) -> None:
        text = planner.plan_instructions(
            "plans/p.md", "plans/p.state.md", done=2, total=6, next_step="Write solver.py"
        )

        self.assertIn("Progress: 2/6 done.", text)
        self.assertIn('Next: "Write solver.py".', text)

    def test_addendum_omits_progress_when_there_is_none(self) -> None:
        text = planner.plan_instructions("plans/p.md", "plans/p.state.md")

        self.assertNotIn("Progress:", text)

    def test_addendum_requires_a_tick_in_the_same_turn(self) -> None:
        text = planner.plan_instructions("plans/p.md", "plans/p.state.md")

        self.assertIn("same turn you finish it", text)
        self.assertIn("never batch ticks", text)
        self.assertIn("checklist_status()", text)
        # The old "tick everything before you answer" line is what licensed batching.
        self.assertNotIn("Before your final answer", text)

    def test_addendum_says_a_step_is_not_finished_until_ticked(self) -> None:
        text = planner.plan_instructions("plans/p.md", "plans/p.state.md")

        self.assertIn("A step is not finished until its item is ticked", text)


class ReconcilePromptTests(unittest.TestCase):
    def test_prompt_names_both_files_and_forbids_new_work(self) -> None:
        text = planner.reconcile_prompt(
            "plans/p.md", "plans/p.state.md", done=2, total=6
        )

        self.assertIn("plans/p.state.md", text)
        self.assertIn("plans/p.md", text)
        self.assertIn("do not run commands", text)
        self.assertIn("checklist_status()", text)
        self.assertIn("Progress before this check: 2/6", text)

    def test_prompt_asks_for_one_batch_tick(self) -> None:
        text = planner.reconcile_prompt("plans/p.md", "plans/p.state.md")

        self.assertIn("tick_checklist_item(indexes=[", text)
        self.assertIn("Progress before this check: 0/0", text)


class PlannerPromptTests(unittest.TestCase):
    def test_prompt_frames_the_goal_before_it(self) -> None:
        goal = "Produce `schedule.csv` and execute your solver."

        text = planner.planner_prompt(goal)

        self.assertTrue(text.startswith(planner.PLANNER_PROMPT_PREAMBLE))
        self.assertLess(text.index(planner.PLANNER_PROMPT_PREAMBLE), text.index(goal))

    def test_prompt_keeps_the_goal_verbatim(self) -> None:
        goal = "| ID | Task |\n|---|---|\n| A | Architecture |"

        self.assertIn(goal, planner.planner_prompt(goal))

    def test_prompt_without_a_goal_is_only_the_frame(self) -> None:
        self.assertEqual(planner.planner_prompt("  \n\t"), planner.PLANNER_PROMPT_PREAMBLE)

    def test_frame_says_the_instructions_are_not_for_the_planner(self) -> None:
        self.assertIn("ONLY make a plan", planner.PLANNER_PROMPT_PREAMBLE)
        self.assertIn("Do not start executing it", planner.PLANNER_PROMPT_PREAMBLE)

    def test_planner_prompt_can_carry_the_prior_conversation(self) -> None:
        text = planner.planner_prompt("revise it", history="[user] earlier context")

        self.assertTrue(text.startswith(planner.PLANNER_PROMPT_PREAMBLE))
        self.assertIn("Prior conversation", text)
        self.assertIn("earlier context", text)


class SummaryPromptTests(unittest.TestCase):
    def test_prompt_provides_the_goal_full_plan_and_relevant_context(self) -> None:
        text = planner.summary_prompt(
            "ship the welcome note",
            "## Goal\n\nShip it.\n\n## Steps\n1. one\n2. two\n",
            plan_path=".task/plans/plan-x.md",
            history="[user] earlier discussion",
            previous_plan="# Old plan\n\n## Steps\n1. old\n",
            revised=True,
        )

        self.assertTrue(text.startswith(planner.SUMMARY_PREAMBLE))
        self.assertIn("ship the welcome note", text)
        self.assertIn(".task/plans/plan-x.md", text)
        self.assertIn("## Final plan", text)
        self.assertIn("1. one", text)
        self.assertIn("2. two", text)
        self.assertIn("earlier discussion", text)
        self.assertIn("## Previous plan (for comparison)", text)
        self.assertIn("1. old", text)
        self.assertIn("Revision note", text)

    def test_prompt_requires_all_steps_decisions_limits_and_no_execution(self) -> None:
        preamble = planner.SUMMARY_PREAMBLE

        self.assertIn("ALL steps", preamble)
        self.assertIn("decisions", preamble)
        self.assertIn("constraints/limits", preamble)
        self.assertIn("not restate", preamble)
        self.assertIn("Markdown only", preamble)
        self.assertIn("Do not call tools", preamble)

    def test_prompt_wants_emphasis_instead_of_a_full_replication(self) -> None:
        preamble = planner.SUMMARY_PREAMBLE

        self.assertIn("emphasize the important elements", preamble)
        self.assertIn("do not replicate the full plan", preamble)
        self.assertIn("rewrite every step in detail", preamble)


class TagPlanEntriesTests(unittest.TestCase):
    def test_attempt_and_final_are_recorded_alongside_the_kind(self) -> None:
        captured: list[dict[str, Any]] = []
        append = planner.tag_plan_entries(captured.append, attempt="revise")

        append({"role": "assistant", "content": "final plan", "meta": {"final": True}})

        self.assertEqual(
            captured[-1]["meta"], {"kind": "plan", "attempt": "revise", "final": True}
        )

    def test_no_attempt_adds_no_key_and_existing_meta_keeps_its_own(self) -> None:
        captured: list[dict[str, Any]] = []
        append = planner.tag_plan_entries(captured.append, attempt="draft")

        append({"role": "assistant", "content": "x"})
        append(
            {"role": "assistant", "content": "y", "meta": {"kind": "notice", "attempt": "revise"}}
        )

        self.assertEqual(captured[-2]["meta"], {"kind": "plan", "attempt": "draft"})
        self.assertEqual(captured[-1]["meta"], {"kind": "notice", "attempt": "revise"})

    def test_a_missing_sink_stays_a_noop(self) -> None:
        self.assertIsNone(planner.tag_plan_entries(None, attempt="draft"))

    def test_prompt_without_context_or_revision_omits_optional_sections(self) -> None:
        text = planner.summary_prompt("", "## Steps\n1. one\n")

        self.assertIn("(no goal text)", text)
        self.assertNotIn("Prior conversation", text)
        self.assertNotIn("Revision note", text)
        self.assertNotIn("Previous plan", text)
        self.assertNotIn("## Plan file", text)


class ConversationDigestTests(unittest.TestCase):
    def test_keeps_the_tail_within_the_budget(self) -> None:
        messages = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "early discussion " * 20},
            {"role": "user", "content": "internal notice", "meta": {"kind": "notice"}},
            {"role": "assistant", "content": "late decision"},
        ]

        text = planner.conversation_digest(messages, total_chars=160)

        self.assertIn("late decision", text)
        self.assertIn("earlier conversation omitted", text)
        self.assertNotIn("instructions", text)
        self.assertNotIn("internal notice", text)

    def test_zero_budget_omits_the_history(self) -> None:
        self.assertEqual(
            planner.conversation_digest(
                [{"role": "user", "content": "hello"}], total_chars=0
            ),
            "",
        )

    def test_short_conversation_is_kept_verbatim(self) -> None:
        text = planner.conversation_digest(
            [
                {"role": "user", "content": "hello"},
                {"role": "tool", "content": "skip me"},
            ],
            total_chars=1000,
        )

        self.assertEqual(text, "[user] hello")


if __name__ == "__main__":
    unittest.main()
