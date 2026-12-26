"""Cross-language parity: ``web/events.py`` and ``webui/src/events.ts`` must
agree on the schema version and the exact set of event kinds. No network."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from web import events

_TS_PATH = Path(__file__).resolve().parent.parent / "webui" / "src" / "events.ts"


class EventsParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ts = _TS_PATH.read_text(encoding="utf-8")

    def test_the_schema_version_matches(self):
        match = re.search(r"export const SCHEMA_VERSION = (\d+);", self.ts)
        self.assertIsNotNone(match, "events.ts does not export SCHEMA_VERSION")
        self.assertEqual(int(match.group(1)), events.SCHEMA_VERSION)

    def test_the_kind_sets_match_exactly(self):
        block = re.search(r"export const ALL_KINDS = \[(.*?)\] as const;", self.ts, re.S)
        self.assertIsNotNone(block, "events.ts does not export ALL_KINDS")
        ts_kinds = set(re.findall(r'"([a-z_]+)"', block.group(1)))
        self.assertEqual(
            ts_kinds,
            set(events.ALL_KINDS),
            "events.ts and events.py disagree on the event kinds",
        )

    def test_the_python_constructor_satisfies_the_ts_parser_shape(self):
        payload = events.event(events.KIND_RUN_STARTED, "run-1", goal="g")
        self.assertEqual(payload["v"], events.SCHEMA_VERSION)
        self.assertIn(payload["type"], events.ALL_KINDS)
        self.assertIsInstance(payload["run_id"], str)
        float(payload["ts"])

    def test_the_ts_parser_rejects_versions_other_than_the_constant(self):
        # isEvent() must compare against the exported constant, not a literal
        # that could drift from SCHEMA_VERSION.
        self.assertRegex(
            self.ts,
            re.compile(r"function isEvent[\s\S]*?record\.v !== SCHEMA_VERSION"),
        )


if __name__ == "__main__":
    unittest.main()