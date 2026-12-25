"""The versioned event schema: build, validate, and reject unknown shapes. No network."""

from __future__ import annotations

import unittest

from web import events


class EventTests(unittest.TestCase):
    def test_every_kind_builds_and_validates(self):
        for kind in events.ALL_KINDS:
            payload = events.event(kind, "run-1")
            self.assertEqual(payload["type"], kind)
            self.assertEqual(payload["run_id"], "run-1")
            self.assertEqual(payload["v"], events.SCHEMA_VERSION)
            self.assertTrue(events.is_event(payload))

    def test_unknown_kinds_raise(self):
        with self.assertRaises(ValueError):
            events.event("not_a_kind")

    def test_validation_rejects_malformed_payloads(self):
        self.assertFalse(events.is_event(None))
        self.assertFalse(events.is_event("nope"))
        self.assertFalse(events.is_event({"type": events.KIND_LOOP}))
        stale = events.event(events.KIND_LOOP, "run-1")
        stale["v"] = events.SCHEMA_VERSION - 1
        self.assertFalse(events.is_event(stale))
        bad_ts = events.event(events.KIND_LOOP, "run-1")
        bad_ts["ts"] = "not-a-number"
        self.assertFalse(events.is_event(bad_ts))


if __name__ == "__main__":
    unittest.main()
