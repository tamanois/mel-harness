"""Duration formatting at the unit boundaries."""

from __future__ import annotations

import unittest

from core.metrics import format_duration


class FormatDurationTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(format_duration(0.412), "412ms")
        self.assertEqual(format_duration(4.7), "4.7s")
        self.assertEqual(format_duration(123.4), "2m03.4s")
        self.assertEqual(format_duration(3900), "1h05m")
        self.assertEqual(format_duration(None), "?")

    def test_rounding_never_shows_sixty_seconds(self):
        self.assertEqual(format_duration(59.96), "1m00.0s")
        self.assertEqual(format_duration(239.97), "4m00.0s")


if __name__ == "__main__":
    unittest.main()
