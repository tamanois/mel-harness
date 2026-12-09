"""Context budget helpers: estimation, capping, elision and compaction. No network."""

from __future__ import annotations

import unittest
from typing import Any

from client.context import (
    Composition,
    PromptUsage,
    cap_tool_result,
    compact_history,
    elide_old_tool_results,
    estimate_request,
    estimate_text,
    hard_limit_exceeded,
    should_compact,
    should_compact_tokens,
)


def _assert_paired(case: unittest.TestCase, messages: list[dict[str, Any]]) -> None:
    """Every tool message must follow an assistant turn that declared its id."""
    declared: set[str] = set()
    for message in messages:
        if message.get("role") == "assistant":
            declared = {str(call.get("id")) for call in message.get("tool_calls") or []}
        elif message.get("role") == "tool":
            case.assertIn(str(message.get("tool_call_id")), declared)


class EstimateTests(unittest.TestCase):
    def test_empty_text_costs_nothing(self) -> None:
        self.assertEqual(estimate_text(""), 0)

    def test_any_text_costs_at_least_one_token(self) -> None:
        self.assertEqual(estimate_text("a"), 1)

    def test_four_characters_are_one_token(self) -> None:
        self.assertEqual(estimate_text("abcd"), 1)
        self.assertEqual(estimate_text("a" * 400), 100)

    def test_composition_splits_the_prompt_into_parts(self) -> None:
        messages = [
            {"role": "system", "content": "s" * 400},
            {"role": "user", "content": "u" * 400},
            {"role": "tool", "tool_call_id": "1", "content": "t" * 400},
        ]
        tools = [{"type": "function", "function": {"name": "read_file"}}]

        composition = estimate_request(messages, tools)

        self.assertGreaterEqual(composition.system, 100)
        self.assertGreaterEqual(composition.tool_results, 100)
        self.assertGreater(composition.tools, 0)
        # The breakdowns are subsets of the message total, never additions.
        self.assertEqual(composition.total, composition.messages + composition.tools)

    def test_format_reports_the_limit(self) -> None:
        composition = Composition(system=1, tools=2, messages=3, tool_results=4)
        self.assertIn("prompt~5", composition.format(100))
        self.assertIn("limit=100", composition.format(100))


class ThresholdTests(unittest.TestCase):
    def test_compaction_triggers_at_the_ratio(self) -> None:
        at_limit = Composition(system=0, tools=0, messages=750, tool_results=0)

        self.assertTrue(should_compact(at_limit, 1000, 0.75))
        self.assertFalse(should_compact(at_limit, 1000, 0.8))

    def test_a_zero_limit_never_compacts(self) -> None:
        composition = Composition(system=0, tools=0, messages=10, tool_results=0)
        self.assertFalse(should_compact(composition, 0, 0.75))

    def test_hard_limit_is_exclusive(self) -> None:
        composition = Composition(system=0, tools=0, messages=1000, tool_results=0)

        self.assertFalse(hard_limit_exceeded(composition, 1000))
        self.assertTrue(hard_limit_exceeded(composition, 999))

    def test_token_threshold_matches_the_composition_threshold(self) -> None:
        composition = Composition(system=0, tools=0, messages=750, tool_results=0)

        self.assertTrue(should_compact_tokens(composition.total, 1000, 0.75))
        self.assertFalse(should_compact_tokens(749, 1000, 0.75))
        self.assertFalse(should_compact_tokens(10_000, 0, 0.75))


class PromptUsageTests(unittest.TestCase):
    def _messages(self, count: int, size: int = 400) -> list[dict[str, Any]]:
        return [{"role": "user", "content": "a" * size} for _ in range(count)]

    def test_without_usage_it_falls_back_to_the_estimate(self) -> None:
        usage = PromptUsage()

        self.assertFalse(usage.active)
        self.assertEqual(usage.total(self._messages(2)), estimate_request(self._messages(2)).total)

    def test_the_real_count_replaces_the_estimate_of_the_measured_prefix(self) -> None:
        usage = PromptUsage()
        prefix = self._messages(2)

        usage.update({"prompt_tokens": 40_000}, len(prefix))

        # 40k real + 4 tokens for one 16-char message + its 4-token overhead.
        self.assertEqual(usage.total(prefix + self._messages(1, size=16)), 40_000 + 8)

    def test_the_delta_is_measured_from_the_anchor_only(self) -> None:
        usage = PromptUsage()
        prefix = self._messages(3)

        usage.update({"prompt_tokens": 900}, len(prefix))

        self.assertEqual(usage.total(prefix), 900)
        self.assertEqual(usage.total(prefix + self._messages(2, size=16)), 900 + 16)

    def test_a_missing_or_zero_count_invalidates_the_anchor(self) -> None:
        usage = PromptUsage()
        usage.update({"prompt_tokens": 500}, 1)
        usage.update({}, 1)

        self.assertFalse(usage.active)
        self.assertEqual(usage.total(self._messages(1)), estimate_request(self._messages(1)).total)

        usage.update({"prompt_tokens": 0}, 1)
        self.assertFalse(usage.active)

    def test_a_non_numeric_count_is_ignored(self) -> None:
        usage = PromptUsage()
        usage.update({"prompt_tokens": "lots"}, 1)

        self.assertFalse(usage.active)

    def test_invalidate_drops_back_to_the_estimate(self) -> None:
        usage = PromptUsage()
        messages = self._messages(2)
        usage.update({"prompt_tokens": 9_000}, len(messages))

        usage.invalidate()

        self.assertFalse(usage.active)
        self.assertEqual(usage.total(messages), estimate_request(messages).total)

    def test_a_list_shorter_than_the_anchor_falls_back_to_the_estimate(self) -> None:
        usage = PromptUsage()
        usage.update({"prompt_tokens": 700}, 5)
        messages = self._messages(1, size=16)

        # A count for a longer list cannot describe a shorter one.
        self.assertEqual(usage.total(messages), estimate_request(messages).total)


class CapTests(unittest.TestCase):
    def test_short_results_are_untouched(self) -> None:
        self.assertEqual(cap_tool_result("abc", 10), "abc")

    def test_zero_disables_the_cap(self) -> None:
        self.assertEqual(cap_tool_result("a" * 100, 0), "a" * 100)

    def test_truncation_says_how_much_was_dropped(self) -> None:
        capped = cap_tool_result("a" * 100, 40)

        self.assertTrue(capped.startswith("a" * 40))
        self.assertIn("truncated 60 chars", capped)


class ElisionTests(unittest.TestCase):
    def _messages(self, count: int) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
        for index in range(count):
            messages.append(
                {"role": "tool", "tool_call_id": str(index), "content": f"result-{index}"}
            )
        return messages

    def test_old_results_are_replaced_and_recent_ones_kept(self) -> None:
        messages, elided = elide_old_tool_results(
            self._messages(5),
            keep_last=2,
            descriptions={"0": "read_file('a')"},
        )

        self.assertEqual(messages[-1]["content"], "result-4")
        self.assertEqual(messages[-2]["content"], "result-3")
        self.assertIn("elided", messages[-3]["content"])
        # The label comes from the description recorded for that call id.
        self.assertIn("read_file('a')", messages[1]["content"])
        # Pairing survives the rewrite.
        self.assertEqual(messages[-3]["tool_call_id"], "2")
        self.assertEqual(elided, {"0", "1", "2"})

    def test_short_histories_are_untouched(self) -> None:
        original = self._messages(2)

        messages, elided = elide_old_tool_results(original, keep_last=6)

        self.assertEqual(messages, original)
        self.assertEqual(elided, set())

    def test_elided_ids_accumulate_across_passes(self) -> None:
        _, first = elide_old_tool_results(self._messages(5), keep_last=2)

        _, second = elide_old_tool_results(
            self._messages(5), keep_last=2, already_elided=first
        )

        self.assertEqual(first, second)

    def _sized(self, count: int, size: int) -> list[dict[str, Any]]:
        return [
            {"role": "tool", "tool_call_id": str(index), "content": "x" * size}
            for index in range(count)
        ]

    def test_keep_bytes_zero_disables_elision(self) -> None:
        original = self._sized(5, 100)

        messages, elided = elide_old_tool_results(original, keep_last=1, keep_bytes=0)

        self.assertEqual(messages, original)
        self.assertEqual(elided, set())

    def test_byte_budget_keeps_recent_results_then_stops(self) -> None:
        # 100 bytes each, budget 250, floor 1: the newest two fit, the rest go.
        messages, elided = elide_old_tool_results(
            self._sized(5, 100), keep_last=1, keep_bytes=250
        )

        self.assertEqual(messages[-1]["content"], "x" * 100)
        self.assertEqual(messages[-2]["content"], "x" * 100)
        self.assertIn("elided", messages[-3]["content"])
        self.assertEqual(elided, {"0", "1", "2"})

    def test_recency_floor_survives_an_oversized_result(self) -> None:
        # Two 100-byte results with a 50-byte budget: the floor still keeps both.
        messages, elided = elide_old_tool_results(
            self._sized(4, 100), keep_last=2, keep_bytes=50
        )

        self.assertEqual(messages[-1]["content"], "x" * 100)
        self.assertEqual(messages[-2]["content"], "x" * 100)
        self.assertIn("elided", messages[-3]["content"])
        self.assertEqual(elided, {"0", "1"})


class CompactionTests(unittest.TestCase):
    def _conversation(self) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first ask"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "r1"},
            {"role": "user", "content": "second ask"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "third ask"},
            {"role": "assistant", "content": "final"},
        ]

    def test_keeps_system_first_user_notice_and_tail(self) -> None:
        compacted = compact_history(self._conversation(), keep_last=1)

        self.assertEqual(compacted[0], {"role": "system", "content": "sys"})
        self.assertEqual(compacted[1], {"role": "user", "content": "first ask"})
        self.assertIn("context compacted", str(compacted[2]["content"]))
        self.assertEqual(compacted[3]["role"], "user")
        self.assertEqual(compacted[-1]["content"], "final")
        _assert_paired(self, compacted)

    def test_notice_carries_notes_and_summary(self) -> None:
        compacted = compact_history(
            self._conversation(),
            keep_last=1,
            summary="we did things",
            notes=("Plan: plans/p.md",),
        )

        notice = next(
            message
            for message in compacted
            if message.get("role") == "user" and "context compacted" in str(message.get("content"))
        )
        self.assertIn("Plan: plans/p.md", notice["content"])
        self.assertIn("we did things", notice["content"])

    def test_tail_never_orphans_a_tool_result(self) -> None:
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "ask"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "r"},
            {"role": "assistant", "content": "answer"},
        ]

        compacted = compact_history(messages, keep_last=1)

        _assert_paired(self, compacted)

    def test_a_single_goal_turn_compacts_at_a_tool_group(self) -> None:
        # One user goal, then two assistant/tool groups: the tail must start at the
        # second assistant group, dropping the first, while keeping tool pairing.
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "do the whole task"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "first result"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "2"}]},
            {"role": "tool", "tool_call_id": "2", "content": "second result"},
            {"role": "assistant", "content": "done"},
        ]

        compacted = compact_history(messages, keep_last=1)

        contents = "".join(str(message.get("content")) for message in compacted)
        self.assertNotIn("first result", contents)
        self.assertIn("second result", contents)
        _assert_paired(self, compacted)
        self.assertLess(len(compacted), len(messages))

    def test_system_message_is_not_duplicated(self) -> None:
        compacted = compact_history(self._conversation(), keep_last=50)

        system = [message for message in compacted if message.get("role") == "system"]
        self.assertEqual(len(system), 1)


if __name__ == "__main__":
    unittest.main()
