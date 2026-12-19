"""Unit tests for the per-agent tool policy in ``tools/policy.py`` (no network)."""

from __future__ import annotations

import unittest
from typing import Any

from tools.policy import (
    ToolGate,
    ToolPolicy,
    apply_overrides,
    apply_settings,
    parse_tool_names,
    resolve,
)
from tools.spec import ToolSet, ToolSpec


def _toolset(*names: str) -> ToolSet:
    return ToolSet.of(
        *(
            ToolSpec.from_schema(
                {
                    "type": "function",
                    "function": {"name": name, "parameters": {"type": "object"}},
                },
                lambda: {},
            )
            for name in names
        )
    )


class ParseToolNamesTests(unittest.TestCase):
    def test_blank_text_has_no_names(self) -> None:
        self.assertEqual(parse_tool_names(""), frozenset())
        self.assertEqual(parse_tool_names(" , ,"), frozenset())

    def test_names_are_trimmed_and_deduplicated(self) -> None:
        self.assertEqual(parse_tool_names(" a, b ,a"), frozenset({"a", "b"}))


class ToolPolicyTests(unittest.TestCase):
    def test_the_default_policy_allows_everything(self) -> None:
        self.assertIsNone(ToolPolicy().allow)
        self.assertEqual(ToolPolicy().deny, frozenset())

    def test_only_narrows_an_existing_allow_list(self) -> None:
        policy = ToolPolicy(allow=frozenset({"a", "b"})).only("b", "c")

        self.assertEqual(policy.allow, frozenset({"b"}))

    def test_only_never_adds_a_tool_the_base_policy_excluded(self) -> None:
        policy = ToolPolicy(allow=frozenset({"a"})).only("b")

        self.assertEqual(policy.allow, frozenset())

    def test_without_records_a_denial(self) -> None:
        policy = ToolPolicy().without("a", "b")

        self.assertEqual(policy.deny, frozenset({"a", "b"}))

    def test_disable_records_a_persistent_removal(self) -> None:
        policy = ToolPolicy().disable("a", "b")

        self.assertEqual(policy.disabled, frozenset({"a", "b"}))

    def test_apply_overrides_layers_only_then_deny(self) -> None:
        policy = apply_overrides(
            ToolPolicy(allow=frozenset({"a", "b"})),
            only="a,b,c",
            deny="b",
        )

        self.assertEqual(policy.allow, frozenset({"a", "b"}))
        self.assertEqual(policy.deny, frozenset({"b"}))

    def test_apply_overrides_layers_disabled_last(self) -> None:
        policy = apply_overrides(
            ToolPolicy(allow=frozenset({"a", "b", "c"})),
            only="a,b,c",
            deny="b",
            disabled="a",
        )

        self.assertEqual(policy.allow, frozenset({"a", "b", "c"}))
        self.assertEqual(policy.deny, frozenset({"b"}))
        self.assertEqual(policy.disabled, frozenset({"a"}))

    def test_apply_settings_reads_every_exclusion_field(self) -> None:
        settings = type(
            "FakeSettings",
            (),
            {
                "llm_agent_tool_only": "a,b",
                "llm_agent_tool_deny": "b",
                "llm_agent_tool_disabled": "a",
            },
        )()

        policy = apply_settings(ToolPolicy(allow=frozenset({"a", "b"})), settings)

        self.assertEqual(policy.allow, frozenset({"a", "b"}))
        self.assertEqual(policy.deny, frozenset({"b"}))
        self.assertEqual(policy.disabled, frozenset({"a"}))

    def test_apply_overrides_with_empty_settings_changes_nothing(self) -> None:
        policy = ToolPolicy(allow=frozenset({"a"}))

        self.assertEqual(apply_overrides(policy, only="", deny=""), policy)


class ResolveTests(unittest.TestCase):
    def test_the_default_policy_keeps_every_tool(self) -> None:
        with self.assertLogs("tools.policy", level="INFO"):
            resolved = resolve(_toolset("a", "b"), ToolPolicy(), label="test")

        self.assertEqual(resolved.names, ("a", "b"))

    def test_an_allow_list_drops_the_rest_and_records_why(self) -> None:
        with self.assertLogs("tools.policy", level="INFO") as logs:
            resolved = resolve(_toolset("a", "b", "c"), ToolPolicy(allow=frozenset({"b"})), label="t")

        self.assertEqual(resolved.names, ("b",))
        output = "\n".join(logs.output)
        self.assertIn("label=t", output)
        self.assertIn("a:not_allowed", output)
        self.assertIn("c:not_allowed", output)

    def test_deny_wins_over_allow(self) -> None:
        policy = ToolPolicy(allow=frozenset({"a", "b"}), deny=frozenset({"b"}))

        with self.assertLogs("tools.policy", level="INFO") as logs:
            resolved = resolve(_toolset("a", "b"), policy, label="t")

        self.assertEqual(resolved.names, ("a",))
        self.assertIn("b:denied", "\n".join(logs.output))

    def test_disabled_wins_and_is_reported_distinctly(self) -> None:
        policy = ToolPolicy(
            allow=frozenset({"a", "b"}), disabled=frozenset({"a"})
        )

        with self.assertLogs("tools.policy", level="INFO") as logs:
            resolved = resolve(_toolset("a", "b"), policy, label="t")

        self.assertEqual(resolved.names, ("b",))
        self.assertIn("a:disabled", "\n".join(logs.output))

    def test_deny_and_disabled_never_undo_each_other(self) -> None:
        policy = apply_overrides(
            ToolPolicy(allow=frozenset({"a", "b", "c"})),
            only="a,b,c",
            deny="b",
            disabled="b,c",
        )

        with self.assertLogs("tools.policy", level="INFO"):
            resolved = resolve(_toolset("a", "b", "c"), policy, label="t")

        self.assertEqual(resolved.names, ("a",))

    def test_an_allowed_tool_that_was_not_built_is_reported(self) -> None:
        policy = ToolPolicy(allow=frozenset({"a", "typo"}))

        with self.assertLogs("tools.policy", level="INFO") as logs:
            resolved = resolve(_toolset("a"), policy, label="planner")

        self.assertEqual(resolved.names, ("a",))
        self.assertIn("unbuilt=typo", "\n".join(logs.output))


class ToolGateTests(unittest.TestCase):
    def _gate(self, **fields: Any) -> ToolGate:
        return ToolGate(**fields)

    def test_an_unset_gate_may_build_anything(self) -> None:
        self.assertTrue(self._gate().may_build("a"))
        self.assertTrue(self._gate().may_build("a", "b"))

    def test_a_family_is_skipped_only_when_every_name_is_excluded(self) -> None:
        gate = self._gate(disabled=frozenset({"a"}))

        self.assertFalse(gate.may_build("a"))
        self.assertTrue(gate.may_build("a", "b"))

    def test_deny_also_blocks_building(self) -> None:
        gate = self._gate(deny=frozenset({"a", "b"}))

        self.assertFalse(gate.may_build("a", "b"))
        self.assertTrue(gate.may_build("a", "c"))

    def test_only_skips_families_outside_the_allow_list(self) -> None:
        gate = self._gate(only=frozenset({"a"}))

        self.assertTrue(gate.may_build("a", "b"))
        self.assertFalse(gate.may_build("c"))
        self.assertFalse(gate.may_build("b", "c"))

    def test_from_settings_reads_all_three_lists(self) -> None:
        settings = type(
            "FakeSettings",
            (),
            {
                "llm_agent_tool_only": "x",
                "llm_agent_tool_deny": "a",
                "llm_agent_tool_disabled": "b",
            },
        )()

        gate = ToolGate.from_settings(settings)

        self.assertEqual(gate.only, frozenset({"x"}))
        self.assertEqual(gate.excluded, frozenset({"a", "b"}))
        self.assertTrue(gate.may_build("x"))
        self.assertFalse(gate.may_build("b"))


if __name__ == "__main__":
    unittest.main()
