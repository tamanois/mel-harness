"""Skills library, skills/save_skill tools and the skill-author agent (no network)."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import skill_author  # noqa: E402
from agents.skills import SkillStore  # noqa: E402
from chromadb.api.types import EmbeddingFunction  # noqa: E402
from core.config import Settings  # noqa: E402
from tests import support  # noqa: E402
from tools.skill import (  # noqa: E402
    SAVE_SKILL_TOOL,
    SKILLS_INSTRUCTIONS,
    SKILLS_TOOL,
    save_skill,
    save_skill_tool,
    skill_author_prompt,
    skills,
    skills_tool,
)
from tools.spec import ToolSet, ToolSpec  # noqa: E402


class FakeEmbeddingFunction(EmbeddingFunction):
    """Deterministic word-hash embeddings so tests never download the ONNX model."""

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
        return "test-fake"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config) -> "FakeEmbeddingFunction":
        return FakeEmbeddingFunction()


def _store(path: Path, **overrides: Any) -> SkillStore:
    values: dict[str, Any] = {
        "embedding_function": FakeEmbeddingFunction(),
        "recall_k": 5,
        "recall_max_chars": 10_000,
        "dedupe_threshold": 0.999,
    }
    values.update(overrides)
    return SkillStore(path, **values)


def _write_skill(
    root: Path,
    folder: str,
    *,
    name: str | None = None,
    description: str = "Compresses images before uploading them.",
    body: str = "# Steps\nDo the thing.",
) -> None:
    skill_dir = root / folder
    skill_dir.mkdir(parents=True, exist_ok=True)
    frontmatter = "---\n"
    if name is not None:
        frontmatter += f"name: {name}\n"
    frontmatter += f"description: {description}\n---\n"
    (skill_dir / "SKILL.md").write_text(frontmatter + body + "\n", encoding="utf-8")


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "browser_mcp_command": "",
        "computer_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return support.settings(**values)


def _toolset(*names: str) -> ToolSet:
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


class FakeRunResult:
    """Enough of a RunResult for ``save_skill``'s outcome parsing."""

    def __init__(self, text: str, status: Any = "completed", stop_reason: Any = None):
        self.text = text
        self.status = status
        self.stop_reason = stop_reason
        self.iterations = 2
        self.tool_calls_made = 3


class SkillStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "skills"

    def test_scan_reads_frontmatter_and_skips_non_skill_folders(self) -> None:
        _write_skill(self.root, "compress-images", name="compress-images")
        (self.root / "plain-folder").mkdir()
        (self.root / "plain-folder" / "readme.md").write_text("not a skill", encoding="utf-8")
        (self.root / ".index").mkdir()

        listed = _store(self.root).list_skills()

        self.assertEqual(listed["count"], 1)
        skill = listed["skills"][0]
        self.assertEqual(skill["name"], "compress-images")
        self.assertEqual(skill["dir"], "compress-images")
        self.assertIn("Compresses images", skill["description"])

    def test_missing_frontmatter_falls_back_to_folder_and_first_lines(self) -> None:
        skill_dir = self.root / "quick-notes"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "# Quick notes\n\nCaptures short meeting notes into one file.\n", encoding="utf-8"
        )

        skills_list = _store(self.root).list_skills()["skills"]

        self.assertEqual(skills_list[0]["name"], "quick-notes")
        self.assertEqual(skills_list[0]["description"], "Captures short meeting notes into one file.")

    def test_list_includes_the_bundled_files(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")
        (self.root / "alpha" / "scripts").mkdir()
        (self.root / "alpha" / "scripts" / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")

        skill = _store(self.root).list_skills()["skills"][0]

        self.assertIn("alpha/SKILL.md", skill["files"])
        self.assertIn("alpha/scripts/run.sh", skill["files"])

    def test_read_returns_a_bounded_window(self) -> None:
        _write_skill(self.root, "alpha", name="alpha", body="\n".join(f"line {i}" for i in range(50)))

        result = _store(self.root).read_skill("alpha", max_lines=5)

        self.assertEqual(result["name"], "alpha")
        self.assertEqual(len(result["content"].splitlines()), 5)
        self.assertNotIn("line 10", result["content"])

    def test_skill_results_carry_the_absolute_skill_dir(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")
        store = _store(self.root)
        expected = str((self.root / "alpha").resolve())

        listed = store.list_skills()["skills"][0]
        searched = next(
            item for item in store.search("alpha")["results"] if item["name"] == "alpha"
        )
        read = store.read_skill("alpha")

        self.assertTrue(Path(expected).is_absolute())
        self.assertEqual(listed["skill_dir"], expected)
        self.assertEqual(searched["skill_dir"], expected)
        self.assertEqual(read["skill_dir"], expected)

    def test_read_rejects_paths_escaping_the_skill_folder(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")

        # ".." is rejected outright; an absolute file is confined lexically inside
        # the skill folder (the joined path stays under the sandbox root).
        with self.assertRaises(ValueError):
            _store(self.root).read_skill("alpha", file="../../secrets.txt")
        with self.assertRaises((ValueError, FileNotFoundError)):
            _store(self.root).read_skill("alpha", file="/etc/passwd")

    def test_read_of_an_unknown_skill_lists_the_known_ones(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")

        with self.assertRaises(ValueError) as caught:
            _store(self.root).read_skill("beta")

        self.assertIn("alpha", str(caught.exception))

    def test_text_search_ranks_the_matching_skill(self) -> None:
        _write_skill(self.root, "compress-images", name="compress-images")
        _write_skill(self.root, "git-release", name="git-release", description="Cuts a release tag.")

        result = _store(self.root).search("compress images before upload")

        self.assertEqual(result["results"][0]["name"], "compress-images")
        self.assertIn("text", result["results"][0]["source"])

    def test_search_without_a_query_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _store(self.root).search("   ")

    def test_search_respects_the_recall_budget(self) -> None:
        for index in range(6):
            _write_skill(self.root, f"skill-{index}", name=f"skill-{index}", description="word " * 40)
        store = _store(self.root, recall_k=5, recall_max_chars=60)

        result = store.search("word")

        self.assertTrue(result["truncated"])
        self.assertLessEqual(sum(len(item["description"]) for item in result["results"]), 60)

    def test_refresh_picks_up_external_changes(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")
        store = _store(self.root)
        self.assertEqual(store.list_skills()["count"], 1)

        _write_skill(self.root, "beta", name="beta", description="Freshly dropped in.")
        refreshed = store.refresh()

        self.assertEqual(refreshed["count"], 2)
        listed = store.list_skills()["skills"]
        self.assertEqual({item["name"] for item in listed}, {"alpha", "beta"})

        shutil.rmtree(self.root / "alpha")
        store.refresh()

        self.assertEqual({item["name"] for item in store.list_skills()["skills"]}, {"beta"})

    def test_embedding_failure_degrades_to_text_only_search(self) -> None:
        _write_skill(self.root, "alpha", name="alpha", description="Bundles assets for offline use.")
        with mock.patch("chromadb.PersistentClient", side_effect=RuntimeError("no chroma")):
            store = _store(self.root)

        result = store.search("bundle assets")

        self.assertEqual(store._collection, None)
        self.assertEqual(result["results"][0]["name"], "alpha")
        self.assertEqual(result["results"][0]["source"], "text")

    def test_similarity_marks_a_near_duplicate(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")
        store = _store(self.root, dedupe_threshold=0.0)

        result = store.search("alpha")

        self.assertTrue(result["results"][0]["near_duplicate"])

    def test_the_index_lives_outside_the_library_root(self) -> None:
        store = _store(self.root)

        self.assertEqual(store.index_path, self.root.parent / "skills-index")
        self.assertFalse((self.root / ".index").exists())

    def test_a_legacy_in_root_index_is_migrated(self) -> None:
        legacy = self.root / ".index"
        legacy.mkdir(parents=True)
        (legacy / "marker").write_text("old index", encoding="utf-8")

        store = _store(self.root)

        self.assertFalse(legacy.exists())
        self.assertTrue((store.index_path / "marker").is_file())

    def test_a_legacy_index_is_left_when_a_new_one_exists(self) -> None:
        store = _store(self.root)  # creates the sibling index directory
        (store.index_path / "marker").write_text("new", encoding="utf-8")
        legacy = self.root / ".index"
        legacy.mkdir(parents=True)

        again = _store(self.root)

        self.assertTrue(legacy.is_dir())
        self.assertEqual((again.index_path / "marker").read_text(encoding="utf-8"), "new")

    def test_layout_problems_flags_nested_stray_and_mismatched_names(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")
        _write_skill(self.root, "beta", name="gamma")
        nested = self.root / "skills" / "omega"
        nested.mkdir(parents=True)
        (nested / "SKILL.md").write_text(
            "---\nname: omega\ndescription: One level too deep.\n---\n", encoding="utf-8"
        )
        (self.root / "notes.txt").write_text("hello", encoding="utf-8")
        (self.root / "empty-thing").mkdir()

        problems = _store(self.root).layout_problems()

        self.assertTrue(any("one level too deep" in problem for problem in problems))
        self.assertTrue(any("stray file" in problem for problem in problems))
        self.assertTrue(any("empty-thing" in problem for problem in problems))
        self.assertTrue(
            any("beta/" in problem and "gamma" in problem for problem in problems)
        )

    def test_layout_problems_is_clean_for_a_well_formed_library(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")

        self.assertEqual(_store(self.root).layout_problems(), [])


class SkillsToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "skills"
        _write_skill(self.root, "alpha", name="alpha")
        self.store = _store(self.root)

    def test_list_search_and_read_dispatch(self) -> None:
        self.assertEqual(skills(self.store, action="list")["count"], 1)
        self.assertEqual(skills(self.store, action="search", query="alpha")["count"], 1)
        self.assertEqual(skills(self.store, action="read", name="alpha")["name"], "alpha")

    def test_unknown_action_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            skills(self.store, action="save")

    def test_the_toolset_binds_the_handler(self) -> None:
        toolset = skills_tool(self.store)

        self.assertEqual(toolset.names, (SKILLS_TOOL["function"]["name"],))
        listed = toolset.handlers["skills"](action="list")
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["skills"][0]["skill_dir"], str((self.root / "alpha").resolve()))

    def test_toolset_without_authoring_hides_the_save_skill_mention(self) -> None:
        toolset = skills_tool(self.store, allow_authoring=False)

        self.assertEqual(toolset.names, (SKILLS_TOOL["function"]["name"],))
        schema = toolset.schemas[0]
        self.assertNotIn("save_skill", schema["function"]["description"])
        self.assertIn("skill_dir", schema["function"]["description"])


class SaveSkillToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "skills"
        self.store = _store(self.root)

    def test_objective_and_context_are_required(self) -> None:
        with self.assertRaises(ValueError):
            save_skill(lambda prompt: "", self.store, "   ", "context")
        with self.assertRaises(ValueError):
            save_skill(lambda prompt: "", self.store, "objective", "")

    def test_the_prompt_carries_the_objective_and_the_method(self) -> None:
        seen: list[str] = []

        def runner(prompt: str) -> str:
            seen.append(prompt)
            return "created alpha"

        result = save_skill(runner, self.store, "Compress images", "Use scripts/compress.sh with --keep")

        prompt = skill_author_prompt("Compress images", "Use scripts/compress.sh with --keep")
        # The handler builds the same prompt the wiring shows.
        self.assertIn("Compress images", prompt)
        self.assertIn("scripts/compress.sh", prompt)
        self.assertEqual(seen[0], prompt)
        self.assertEqual(result["feedback"], "created alpha")
        self.assertFalse(result["truncated"])
        # The author wrote nothing, so the verified summary says so and hints.
        self.assertEqual(result["summary"], "no change to the skills library")
        self.assertIn("did not change", result["hint"])

    def test_a_stopped_author_reports_truncation_with_a_hint(self) -> None:
        result = save_skill(
            lambda prompt: FakeRunResult("partial", status="failed", stop_reason="max_agent_loop"),
            self.store,
            "objective",
            "context",
        )

        self.assertTrue(result["truncated"])
        self.assertIn("hint", result)
        self.assertEqual(result["tool_calls"], 3)

    def test_a_created_skill_is_reported_as_a_verified_summary(self) -> None:
        def runner(prompt: str) -> str:
            _write_skill(self.root, "alpha", name="alpha")
            (self.root / "alpha" / "scripts").mkdir()
            (self.root / "alpha" / "scripts" / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            self.store.refresh()
            return "created alpha"

        result = save_skill(runner, self.store, "Alpha thing", "Do the alpha thing")

        self.assertEqual(result["summary"], "created alpha (alpha/, 2 files)")
        self.assertEqual([item["dir"] for item in result["changes"]["created"]], ["alpha"])
        self.assertEqual(result["changes"]["updated"], [])
        self.assertNotIn("hint", result)

    def test_an_updated_skill_is_flagged_not_created(self) -> None:
        _write_skill(self.root, "alpha", name="alpha")
        self.store.refresh()

        def runner(prompt: str) -> str:
            (self.root / "alpha" / "SKILL.md").write_text(
                "---\nname: alpha\ndescription: Refined description.\n---\n# Steps\nRefined.\n",
                encoding="utf-8",
            )
            self.store.refresh()
            return "refined alpha"

        result = save_skill(runner, self.store, "Alpha thing", "Do the alpha thing")

        self.assertEqual([item["dir"] for item in result["changes"]["updated"]], ["alpha"])
        self.assertEqual(result["changes"]["created"], [])
        self.assertIn("updated alpha", result["summary"])
        self.assertNotIn("hint", result)

    def test_a_misplaced_author_is_caught_by_the_layout_check(self) -> None:
        def runner(prompt: str) -> str:
            # The classic mistake: one directory too deep.
            nested = self.root / "skills" / "alpha"
            nested.mkdir(parents=True)
            (nested / "SKILL.md").write_text(
                "---\nname: alpha\ndescription: Mis-placed.\n---\nbody\n", encoding="utf-8"
            )
            self.store.refresh()
            return "created skills/alpha"

        result = save_skill(runner, self.store, "Alpha thing", "Do the alpha thing")

        self.assertEqual(result["summary"], "no change to the skills library")
        self.assertIn("one level too deep", result["hint"])
        self.assertIn("did not change", result["hint"])

    def test_the_toolset_binds_the_handler(self) -> None:
        toolset = save_skill_tool(lambda prompt: "done", self.store)

        self.assertEqual(toolset.names, ("save_skill",))
        self.assertEqual(set(SAVE_SKILL_TOOL["function"]["parameters"]["required"]), {"objective", "context"})
        self.assertEqual(toolset.handlers["save_skill"](objective="o", context="c")["feedback"], "done")


class SkillAuthorAgentTests(unittest.TestCase):
    def test_policy_never_offers_save_skill_or_delegation(self) -> None:
        agent = skill_author.build_skill_author(
            _settings(),
            candidates=_toolset("read_file", "write_file", "exec_command", "skills", "save_skill", "investigate"),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, ["read_file", "write_file", "exec_command", "skills"])
        for forbidden in ("save_skill", "investigate", "job", "global_memory_remember"):
            self.assertNotIn(forbidden, names)

    def test_budgets_come_from_the_dedicated_settings(self) -> None:
        agent = skill_author.build_skill_author(
            _settings(llm_agent_skill_author_max_loop=31, llm_agent_subagent_max_calls=4),
            candidates=_toolset("read_file"),
        )

        self.assertEqual(agent.model_kwargs["max_agent_loop"], 31)
        self.assertEqual(agent.model_kwargs["max_tool_calls_per_loop"], 4)

    def test_the_default_author_budget_is_30(self) -> None:
        agent = skill_author.build_skill_author(_settings(), candidates=_toolset("read_file"))

        self.assertEqual(agent.model_kwargs["max_agent_loop"], 30)

    def test_deny_removes_a_tool_and_its_prompt(self) -> None:
        agent = skill_author.build_skill_author(
            _settings(llm_agent_tool_deny="exec_command"),
            candidates=_toolset("read_file", "write_file", "exec_command", "skills"),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("exec_command", names)
        self.assertNotIn(
            skill_author.SKILL_AUTHOR_TOOL_INSTRUCTIONS["exec_command"], agent.instructions
        )

    def test_instructions_teach_the_library_root_and_dot_dir_rules(self) -> None:
        instructions = skill_author.SKILL_AUTHOR_INSTRUCTIONS
        prompt = skill_author_prompt("objective", "context")

        for text in (instructions, prompt):
            self.assertIn("root IS the skills library", text)
            self.assertIn("never prefix paths with", text)
        self.assertIn("dot-prefixed", instructions)
        self.assertIn("at the library root", prompt)


class SkillsPromptTests(unittest.TestCase):
    def test_skills_instructions_name_skill_dir_and_ban_filesystem_search(self) -> None:
        self.assertIn("skill_dir", SKILLS_INSTRUCTIONS)
        self.assertIn("<skill_dir>", SKILLS_INSTRUCTIONS)
        self.assertIn("Never search the filesystem", SKILLS_INSTRUCTIONS)

    def test_the_skills_tool_description_mentions_skill_dir(self) -> None:
        self.assertIn("skill_dir", SKILLS_TOOL["function"]["description"])

    def test_author_instructions_require_the_portable_placeholder(self) -> None:
        instructions = skill_author.SKILL_AUTHOR_INSTRUCTIONS
        self.assertIn("<skill_dir>", instructions)
        self.assertIn("never hardcode", instructions)


if __name__ == "__main__":
    unittest.main()