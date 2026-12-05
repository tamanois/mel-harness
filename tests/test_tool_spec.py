"""Unit tests for the shared tool shape in ``tools/spec.py`` (no network)."""

from __future__ import annotations

import unittest
from collections.abc import Callable
from typing import Any

from tools.spec import ToolSet, ToolSpec


def _schema(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _handler(name: str) -> Callable[[], dict[str, Any]]:
    def run() -> dict[str, Any]:
        return {"tool": name}

    return run


def _spec(name: str) -> ToolSpec:
    return ToolSpec.from_schema(_schema(name), _handler(name))


class ToolSpecTests(unittest.TestCase):
    def test_name_is_read_from_the_schema(self) -> None:
        self.assertEqual(_spec("read_file").name, "read_file")

    def test_schema_without_a_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ToolSpec.from_schema({"type": "function", "function": {}}, lambda: None)
        with self.assertRaises(ValueError):
            ToolSpec.from_schema({"type": "function"}, lambda: None)

    def test_handler_is_kept_verbatim(self) -> None:
        handler = _handler("a")
        self.assertIs(ToolSpec.from_schema(_schema("a"), handler).handler, handler)


class ToolSetTests(unittest.TestCase):
    def test_names_schemas_and_handlers_line_up(self) -> None:
        toolset = ToolSet.of(_spec("a"), _spec("b"))

        self.assertEqual(toolset.names, ("a", "b"))
        self.assertEqual([tool["function"]["name"] for tool in toolset.schemas], ["a", "b"])
        self.assertEqual(set(toolset.handlers), {"a", "b"})

    def test_an_empty_set_is_falsey(self) -> None:
        toolset = ToolSet()

        self.assertFalse(toolset)
        self.assertEqual(len(toolset), 0)
        self.assertEqual(toolset.schemas, [])
        self.assertEqual(toolset.handlers, {})

    def test_schemas_are_a_copy(self) -> None:
        toolset = ToolSet.of(_spec("a"))

        toolset.schemas.append(_schema("b"))

        self.assertEqual(toolset.names, ("a",))

    def test_merge_keeps_order(self) -> None:
        merged = ToolSet.of(_spec("a")).merge(ToolSet.of(_spec("b")), ToolSet.of(_spec("c")))

        self.assertEqual(merged.names, ("a", "b", "c"))

    def test_a_duplicate_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as raised:
            ToolSet.of(_spec("a")).merge(ToolSet.of(_spec("a")))
        self.assertIn("'a'", str(raised.exception))

        with self.assertRaises(ValueError):
            ToolSet.of(_spec("a"), _spec("a"))

    def test_map_handlers_replaces_only_the_named_tool(self) -> None:
        def replacement() -> dict[str, Any]:
            return {"replaced": True}

        toolset = ToolSet.of(_spec("a"), _spec("b")).map_handlers({"b": replacement})

        self.assertEqual(toolset.handlers["b"](), {"replaced": True})
        self.assertEqual(toolset.handlers["a"](), {"tool": "a"})
        self.assertEqual(toolset.names, ("a", "b"))

    def test_map_handlers_refuses_an_unknown_name(self) -> None:
        with self.assertRaises(ValueError) as raised:
            ToolSet.of(_spec("a")).map_handlers({"typo": lambda: None})

        self.assertIn("typo", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
