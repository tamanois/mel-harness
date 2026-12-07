"""Tests for the delegated vision tool. No network."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tools.files.router import RoutedSandbox
from tools.vision import (
    DESCRIBE_IMAGE_TOOL,
    VISION_SYSTEM_PROMPT,
    describe_image,
    vision_tool,
)


class _Client:
    """A stand-in vision client that records the complete() call."""

    def __init__(self, text: str = "A red square.", model: str = "vision-model") -> None:
        self.text = text
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text, model=self.model)


class VisionToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.workspace = root / "workspace"
        self.task = root / "task"
        (self.workspace / "shots").mkdir(parents=True)
        (self.task / "evidence").mkdir(parents=True)
        (self.workspace / "shots" / "a.png").write_bytes(b"not-a-real-png")
        self.sandbox = RoutedSandbox(self.workspace, self.task)

    def _call(self, client: _Client, **kwargs: Any) -> dict[str, Any]:
        return describe_image(
            _client=client,
            _sandbox=self.sandbox,
            _max_tokens=kwargs.pop("_max_tokens", None),
            _max_images=kwargs.pop("_max_images", 10),
            **kwargs,
        )

    def test_schema_name_and_required_fields(self) -> None:
        function = DESCRIBE_IMAGE_TOOL["function"]

        self.assertEqual(function["name"], "describe_image")
        self.assertEqual(set(function["parameters"]["required"]), {"paths", "purpose"})
        self.assertIn("context", function["parameters"]["properties"])

    def test_vision_tool_returns_one_spec(self) -> None:
        toolset = vision_tool(_Client(), self.sandbox)

        self.assertEqual(toolset.names, ("describe_image",))
        self.assertEqual(set(toolset.handlers), {"describe_image"})

    def test_workspace_path_is_resolved_and_description_returned(self) -> None:
        client = _Client()

        result = self._call(
            client,
            paths=["shots/a.png"],
            purpose="Find the dominant colour.",
            context="A screenshot of the dashboard.",
        )

        self.assertEqual(result["description"], "A red square.")
        self.assertEqual(result["model"], "vision-model")
        self.assertEqual(result["chars"], len("A red square."))
        call = client.calls[0]
        self.assertEqual(call["images"], [self.workspace / "shots" / "a.png"])
        self.assertEqual(call["max_tokens"], None)
        system, user = call["messages"]
        self.assertEqual(system, {"role": "system", "content": VISION_SYSTEM_PROMPT})
        self.assertEqual(user["role"], "user")
        self.assertIn("A screenshot of the dashboard.", user["content"])
        self.assertIn("Find the dominant colour.", user["content"])

    def test_task_path_is_routed_to_task_storage(self) -> None:
        client = _Client()

        self._call(client, paths=[".task/evidence/f.png"], purpose="Describe it.")

        self.assertEqual(client.calls[0]["images"], [self.task / "evidence" / "f.png"])

    def test_http_urls_pass_through(self) -> None:
        client = _Client()
        url = "https://example.com/chart.png"

        self._call(client, paths=[url], purpose="Read the chart.")

        self.assertEqual(client.calls[0]["images"], [url])

    def test_data_urls_are_rejected(self) -> None:
        client = _Client()

        with self.assertRaises(ValueError):
            self._call(client, paths=["data:image/png;base64,AAAA"], purpose="Describe it.")
        self.assertEqual(client.calls, [])

    def test_absolute_paths_and_parent_traversal_are_rejected(self) -> None:
        client = _Client()

        for path in ("/etc/passwd", "../escape.png"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    self._call(client, paths=[path], purpose="Describe it.")
        self.assertEqual(client.calls, [])

    def test_blank_purpose_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._call(_Client(), paths=["shots/a.png"], purpose="   ")

    def test_no_images_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._call(_Client(), paths=[], purpose="Describe it.")

    def test_too_many_images_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._call(
                _Client(),
                paths=["shots/a.png", "shots/a.png"],
                purpose="Describe it.",
                _max_images=1,
            )

    def test_max_tokens_is_forwarded(self) -> None:
        client = _Client()

        self._call(client, paths=["shots/a.png"], purpose="Describe it.", _max_tokens=123)

        self.assertEqual(client.calls[0]["max_tokens"], 123)

    def test_empty_model_text_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            self._call(_Client(text="   "), paths=["shots/a.png"], purpose="Describe it.")

    def test_missing_wiring_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            describe_image(["shots/a.png"], "Describe it.")


if __name__ == "__main__":
    unittest.main()
