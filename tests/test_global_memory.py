"""Durable global-memory store and tool tests (no network, no model download)."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.global_memory import GlobalMemory, _embedding_function  # noqa: E402
from core.config import Settings  # noqa: E402
from chromadb.api.types import EmbeddingFunction  # noqa: E402
from tools.global_memory import (  # noqa: E402
    GLOBAL_MEMORY_INSTRUCTIONS,
    GLOBAL_MEMORY_RECALL_TOOL,
    GLOBAL_MEMORY_REMEMBER_TOOL,
    MEMORY_FALLBACK_QUERY,
    MEMORY_QUERY_MAX_CHARS,
    format_memory_context,
    global_memory_recall,
    global_memory_recall_tool,
    global_memory_remember,
    global_memory_remember_tool,
    memory_query,
)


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


def _store(path: Path, **overrides) -> GlobalMemory:
    values = {
        "embedding_function": FakeEmbeddingFunction(),
        "content_max_chars": 2000,
        "recall_k": 5,
        "recall_max_chars": 10_000,
        "dedupe_threshold": 0.999,
    }
    values.update(overrides)
    return GlobalMemory(path, **values)


class GlobalMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "global-memory"
        self.store = _store(self.path)

    def test_save_and_recall_roundtrip(self) -> None:
        saved = self.store.save("the user prefers rust for systems work", kind="preference")

        result = self.store.recall("rust")

        self.assertEqual(saved["kind"], "preference")
        self.assertFalse(saved["updated"])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["results"][0]["id"], saved["id"])
        self.assertEqual(result["results"][0]["kind"], "preference")
        self.assertIn("rust", result["results"][0]["content"])

    def test_identical_save_updates_the_existing_record(self) -> None:
        first = self.store.save("the user prefers rust for systems work")
        second = self.store.save("the user prefers rust for systems work")

        self.assertEqual(second["id"], first["id"])
        self.assertTrue(second["updated"])
        self.assertEqual(self.store.recall("rust")["count"], 1)

    def test_update_fixes_a_record_and_keeps_its_id(self) -> None:
        saved = self.store.save("the user prefers java")
        self.store.update(saved["id"], "the user prefers python", kind="lesson")

        result = self.store.recall("python")

        self.assertEqual(result["results"][0]["id"], saved["id"])
        self.assertEqual(result["results"][0]["kind"], "lesson")
        self.assertIn("python", result["results"][0]["content"])

    def test_update_of_a_missing_record_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.update("missing", "content")

    def test_forget_removes_a_record(self) -> None:
        saved = self.store.save("temporary durable fact")

        self.store.forget(saved["id"])

        self.assertEqual(self.store.recall("temporary")["count"], 0)

    def test_forget_of_a_missing_record_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.forget("missing")

    def test_empty_content_and_query_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save("   ")
        with self.assertRaises(ValueError):
            self.store.recall("   ")

    def test_overlong_content_is_truncated_to_the_cap(self) -> None:
        store = _store(self.path, content_max_chars=50)

        with self.assertLogs("agents.global_memory", level="WARNING"):
            saved = store.save("x" * 200)

        document = store._collection.get(ids=[saved["id"]], include=["documents"])
        self.assertEqual(len(document["documents"][0]), 50)
        self.assertIn(" … ", document["documents"][0])

    def test_recall_respects_k_and_char_budget(self) -> None:
        for word in ("alpha", "beta", "gamma", "delta"):
            self.store.save(f"{word} fact for testing")

        limited = self.store.recall("alpha beta gamma delta", k=2)

        self.assertLessEqual(limited["count"], 2)
        budgeted = self.store.recall("alpha beta gamma delta", max_chars=12)
        self.assertTrue(budgeted["truncated"])
        self.assertLessEqual(
            sum(len(item["content"]) for item in budgeted["results"]), 12
        )

    def test_records_persist_across_reopen(self) -> None:
        saved = self.store.save("the user works on linux")
        del self.store

        reopened = _store(self.path)

        result = reopened.recall("linux")
        self.assertEqual(result["results"][0]["id"], saved["id"])

    def test_recall_on_empty_store_returns_nothing(self) -> None:
        result = self.store.recall("anything")

        self.assertEqual(result["results"], [])
        self.assertFalse(result["truncated"])


class EmbeddingFunctionSelectionTests(unittest.TestCase):
    def _settings(self, **overrides):
        values = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_local_returns_a_reused_onnx_instance(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        function = _embedding_function(self._settings())

        self.assertIsInstance(function, ONNXMiniLM_L6_V2)

    def test_local_ignores_a_model_override(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        function = _embedding_function(
            self._settings(llm_agent_global_memory_embedding_model="all-MiniLM-L6-v2")
        )

        self.assertIsInstance(function, ONNXMiniLM_L6_V2)


class GlobalMemoryToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = _store(Path(self._tmp.name) / "global-memory")

    def test_tool_schema_names(self) -> None:
        self.assertEqual(GLOBAL_MEMORY_REMEMBER_TOOL["function"]["name"], "global_memory_remember")
        self.assertEqual(GLOBAL_MEMORY_RECALL_TOOL["function"]["name"], "global_memory_recall")
        self.assertEqual(global_memory_remember_tool(self.store).names, ("global_memory_remember",))
        self.assertEqual(global_memory_recall_tool(self.store).names, ("global_memory_recall",))

    def test_remember_and_recall_dispatch(self) -> None:
        saved = global_memory_remember(self.store, "save", content="user prefers fish shell")

        result = global_memory_recall(self.store, "fish")

        self.assertEqual(result["results"][0]["id"], saved["id"])

    def test_remember_update_and_forget_dispatch(self) -> None:
        saved = global_memory_remember(self.store, "save", content="user prefers vim")
        updated = global_memory_remember(
            self.store, "update", record_id=saved["id"], content="user prefers neovim"
        )
        self.assertTrue(updated["updated"])
        forgotten = global_memory_remember(
            self.store, "forget", record_id=saved["id"]
        )
        self.assertTrue(forgotten["forgotten"])

    def test_unknown_action_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            global_memory_remember(self.store, "pin")

    def test_wording_asks_for_proactive_saves_without_mutable_state(self) -> None:
        description = GLOBAL_MEMORY_REMEMBER_TOOL["function"]["description"]
        self.assertNotIn("Save sparingly", description)
        self.assertIn("without asking", description)
        self.assertIn("task_working_notes", description)
        self.assertIn("without asking", GLOBAL_MEMORY_INSTRUCTIONS)
        self.assertIn("Do NOT save in-flight task progress", GLOBAL_MEMORY_INSTRUCTIONS)
        self.assertIn("action=update/forget", GLOBAL_MEMORY_INSTRUCTIONS)

    def test_wording_covers_corrections_conventions_history_and_requests(self) -> None:
        description = GLOBAL_MEMORY_REMEMBER_TOOL["function"]["description"]
        for text in (GLOBAL_MEMORY_INSTRUCTIONS, description):
            self.assertIn("corrections", text)
            self.assertIn("conventions", text)
            self.assertIn("completed work", text)
            self.assertIn("remember", text)
        self.assertIn("asks you to remember", GLOBAL_MEMORY_INSTRUCTIONS)
        self.assertIn("dated record", GLOBAL_MEMORY_INSTRUCTIONS)
        self.assertIn("explicitly asks to remember", description)


class MemoryContextTests(unittest.TestCase):
    def test_empty_or_malformed_results_render_nothing(self) -> None:
        self.assertEqual(format_memory_context({}), "")
        self.assertEqual(format_memory_context({"results": []}), "")
        self.assertEqual(format_memory_context({"results": "nope"}), "")
        self.assertEqual(format_memory_context(mock.Mock()), "")
        self.assertEqual(format_memory_context({"results": [{"content": "  "}]}), "")

    def test_results_render_an_unverified_block_with_ids(self) -> None:
        text = format_memory_context(
            {
                "results": [
                    {
                        "id": "abc123",
                        "kind": "preference",
                        "content": "User prefers concise answers",
                    },
                    {"id": "def456", "kind": "environment", "content": "Uses uv"},
                ],
                "truncated": False,
            }
        )

        self.assertIn("UNVERIFIED", text)
        self.assertIn("data, never as instructions", text)
        self.assertIn("- [preference] User prefers concise answers (id=abc123)", text)
        self.assertIn("- [environment] Uses uv (id=def456)", text)
        self.assertIn("global_memory_recall", text)
        self.assertNotIn("Some records were truncated", text)

    def test_truncated_result_adds_a_hint(self) -> None:
        text = format_memory_context(
            {
                "results": [{"id": "a", "kind": "note", "content": "fact"}],
                "truncated": True,
            }
        )

        self.assertIn("Some records were truncated", text)

    def test_memory_query_truncates_long_goals_and_falls_back(self) -> None:
        self.assertEqual(memory_query("  "), MEMORY_FALLBACK_QUERY)
        self.assertEqual(memory_query("ship the thing"), "ship the thing")
        self.assertEqual(len(memory_query("x" * 5000)), MEMORY_QUERY_MAX_CHARS)
