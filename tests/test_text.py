"""Tests for the shared text helpers. Pure functions, no I/O."""

from __future__ import annotations

import unittest

from core.text import canonical_json, shorten, slug, stringify


class SlugTests(unittest.TestCase):
    def test_takes_the_first_words_of_the_goal(self) -> None:
        self.assertEqual(
            slug("Create a simple product CRUD api with node/express"),
            "create-a-simple-product",
        )

    def test_lowercases_and_collapses_separators(self) -> None:
        self.assertEqual(slug("Fix  the_BUG!! in /auth"), "fix-the-bug-in")

    def test_falls_back_when_nothing_usable_is_left(self) -> None:
        self.assertEqual(slug("!!!"), "goal")
        self.assertEqual(slug(""), "goal")

    def test_respects_the_word_budget(self) -> None:
        self.assertEqual(slug("one two three four five", words=2), "one-two")

    def test_truncates_to_the_character_limit(self) -> None:
        self.assertEqual(slug("a" * 100), "a" * 40)

    def test_never_returns_a_trailing_separator(self) -> None:
        self.assertEqual(slug("a-b", limit=2), "a")

    def test_word_budget_is_at_least_one(self) -> None:
        self.assertEqual(slug("alpha beta", words=0), "alpha")


class ExistingHelperRegressionTests(unittest.TestCase):
    """The helpers the tool loop already relies on must keep their behaviour."""

    def test_stringify_renders_mappings_as_json(self) -> None:
        self.assertEqual(stringify({"b": 1}), '{"b": 1}')

    def test_shorten_reports_the_omitted_size(self) -> None:
        self.assertEqual(shorten("abcdef", limit=3), "abc… (+3 chars)")

    def test_canonical_json_sorts_keys(self) -> None:
        self.assertEqual(canonical_json('{"b": 1, "a": 2}'), '{"a": 2, "b": 1}')

    def test_canonical_json_passes_invalid_json_through(self) -> None:
        self.assertEqual(canonical_json("not json"), "not json")


if __name__ == "__main__":
    unittest.main()
