# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for pyrit.models.identifiers.evaluation_identifier.

Covers the ``EvaluationIdentifier`` abstract base class, the ``_build_eval_dict``
helper, and the ``compute_eval_hash`` free function.
"""

from typing import ClassVar

import pytest

from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    ChildEvalRule,
    ComponentIdentifier,
    EvaluationIdentifier,
    compute_eval_hash,
)
from pyrit.models.identifiers.evaluation_identifier import _build_eval_dict

# ---------------------------------------------------------------------------
# Concrete subclass for testing the ABC
# ---------------------------------------------------------------------------


class _StubEvaluationIdentifier(EvaluationIdentifier):
    """Minimal concrete subclass for testing the abstract base class."""

    CHILD_EVAL_RULES: ClassVar[dict[str, ChildEvalRule]] = {
        "my_target": ChildEvalRule(included_params=frozenset({"model_name"})),
    }


# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

_CHILD_EVAL_RULES: dict[str, ChildEvalRule] = {
    "prompt_target": ChildEvalRule(
        included_params=frozenset({"model_name", "temperature", "top_p"}),
    ),
}


class TestBuildEvalDict:
    """Tests for _build_eval_dict filtering logic."""

    def test_target_child_params_filtered(self):
        """Test that target children only keep behavioral params."""
        child = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"model_name": "gpt-4", "endpoint": "https://example.com"},
        )
        identifier = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child},
        )

        result = _build_eval_dict(
            identifier,
            child_eval_rules=_CHILD_EVAL_RULES,
        )

        # "endpoint" must not appear anywhere in the child sub-dict
        assert "endpoint" not in str(result)
        assert "children" in result

    def test_non_target_child_params_kept(self):
        """Test that non-target children keep all params (full recursive treatment)."""
        child = ComponentIdentifier(
            class_name="SubScorer",
            class_module="pyrit.score",
            params={"threshold": 0.5, "extra": "value"},
        )
        identifier = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"sub_scorer": child},
        )

        result = _build_eval_dict(
            identifier,
            child_eval_rules=_CHILD_EVAL_RULES,
        )

        assert "children" in result

    def test_no_children_produces_flat_dict(self):
        """Test that an identifier with no children produces a dict without 'children' key."""
        identifier = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            params={"threshold": 0.5},
        )

        result = _build_eval_dict(
            identifier,
            child_eval_rules=_CHILD_EVAL_RULES,
        )

        assert "children" not in result
        assert result[ComponentIdentifier.KEY_CLASS_NAME] == "Scorer"


class TestComputeEvalHash:
    """Tests for the compute_eval_hash free function."""

    def test_deterministic(self):
        """Test that the same identifier + config produces the same hash."""
        identifier = ComponentIdentifier(class_name="Scorer", class_module="pyrit.score")
        h1 = compute_eval_hash(identifier, child_eval_rules=_CHILD_EVAL_RULES)
        h2 = compute_eval_hash(identifier, child_eval_rules=_CHILD_EVAL_RULES)
        assert h1 == h2

    def test_empty_rules_returns_component_hash(self):
        """Test that empty child_eval_rules bypasses filtering and returns component hash."""
        child = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"model_name": "gpt-4", "endpoint": "https://example.com"},
        )
        identifier = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child},
        )

        result = compute_eval_hash(
            identifier,
            child_eval_rules={},
        )
        assert result == identifier.hash

    def test_returns_64_char_hex(self):
        """Test that the hash is a 64-char lowercase hex string (SHA-256)."""
        identifier = ComponentIdentifier(class_name="S", class_module="m")
        result = compute_eval_hash(identifier, child_eval_rules=_CHILD_EVAL_RULES)
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)


class TestConditionalUnorderedChildren:
    @pytest.mark.parametrize("opt_in", [None, False, True, "true", 1])
    def test_only_explicit_true_sorts_projected_hashes(self, opt_in: bool | str | int | None) -> None:
        children = [
            ComponentIdentifier(class_name="Child", class_module="test", params={"value": value})
            for value in ("a", "b", "a")
        ]
        parent = ComponentIdentifier(
            class_name="Parent",
            class_module="test",
            params={"unordered": opt_in},
            children={"items": children},
        )
        original = parent.model_dump_json()
        result = _build_eval_dict(parent, child_eval_rules={"items": ChildEvalRule(unordered_when="unordered")})
        hashes = [child.hash for child in children]

        assert result["children"]["items"] == (sorted(hashes) if opt_in is True else hashes)
        assert len(result["children"]["items"]) == 3
        assert parent.model_dump_json() == original

    def test_sort_uses_filtered_child_hashes_not_content_hashes(self) -> None:
        children = [
            ComponentIdentifier(class_name="Target", class_module="test", params={"model": model, "endpoint": endpoint})
            for model, endpoint in [("a", "first"), ("b", "second")]
        ]
        parent = ComponentIdentifier(
            class_name="Parent", class_module="test", params={"unordered": True}, children={"items": children}
        )
        rule = ChildEvalRule(unordered_when="unordered", included_params=frozenset({"model"}))
        result = _build_eval_dict(parent, child_eval_rules={"items": rule})
        expected = [
            ComponentIdentifier(class_name="Target", class_module="test", params={"model": model}).hash
            for model in ("a", "b")
        ]
        assert result["children"]["items"] == sorted(expected)

    def test_order_sensitive_converter_slots_remain_ordered(self) -> None:
        converters = [
            ComponentIdentifier(class_name=name, class_module="pyrit.converter") for name in ("First", "Second")
        ]
        first = ComponentIdentifier(
            class_name="Attack", class_module="test", children={"request_converters": converters}
        )
        second = ComponentIdentifier(
            class_name="Attack", class_module="test", children={"request_converters": list(reversed(converters))}
        )
        assert AtomicAttackEvaluationIdentifier(first).eval_hash != AtomicAttackEvaluationIdentifier(second).eval_hash

    def test_unordered_rule_is_invalid_for_root_params(self) -> None:
        parent = ComponentIdentifier(class_name="Parent", class_module="test")
        with pytest.raises(ValueError, match="own_rule.unordered_when"):
            compute_eval_hash(parent, child_eval_rules={}, own_rule=ChildEvalRule(unordered_when="unordered"))

    def test_omit_when_equal_to_drops_matching_sibling_using_projected_hashes(self) -> None:
        primary = ComponentIdentifier(
            class_name="Target", class_module="test", params={"model": "m", "endpoint": "https://a"}
        )
        secondary_same = ComponentIdentifier(
            class_name="Target", class_module="test", params={"model": "m", "endpoint": "https://b"}
        )
        secondary_other = ComponentIdentifier(
            class_name="Target", class_module="test", params={"model": "other", "endpoint": "https://b"}
        )
        rules = {
            "primary": ChildEvalRule(included_params=frozenset({"model"})),
            "secondary": ChildEvalRule(included_params=frozenset({"model"}), omit_when_equal_to="primary"),
        }
        default = ComponentIdentifier(class_name="Parent", class_module="test", children={"primary": primary})
        with_same = ComponentIdentifier(
            class_name="Parent", class_module="test", children={"primary": primary, "secondary": secondary_same}
        )
        with_other = ComponentIdentifier(
            class_name="Parent", class_module="test", children={"primary": primary, "secondary": secondary_other}
        )

        assert "secondary" not in _build_eval_dict(with_same, child_eval_rules=rules)["children"]
        assert compute_eval_hash(with_same, child_eval_rules=rules) == compute_eval_hash(
            default, child_eval_rules=rules
        )
        assert compute_eval_hash(with_other, child_eval_rules=rules) != compute_eval_hash(
            default, child_eval_rules=rules
        )

    def test_omit_when_equal_to_keeps_child_when_sibling_missing_or_self_referencing(self) -> None:
        child = ComponentIdentifier(class_name="Target", class_module="test", params={"model": "m"})
        missing_sibling = ComponentIdentifier(class_name="Parent", class_module="test", children={"secondary": child})
        missing_rules = {"secondary": ChildEvalRule(omit_when_equal_to="primary")}
        self_rules = {"secondary": ChildEvalRule(omit_when_equal_to="secondary")}

        assert "secondary" in _build_eval_dict(missing_sibling, child_eval_rules=missing_rules)["children"]
        assert "secondary" in _build_eval_dict(missing_sibling, child_eval_rules=self_rules)["children"]

    def test_omit_when_equal_to_is_invalid_for_root_params(self) -> None:
        parent = ComponentIdentifier(class_name="Parent", class_module="test")
        with pytest.raises(ValueError, match="own_rule.omit_when_equal_to"):
            compute_eval_hash(parent, child_eval_rules={}, own_rule=ChildEvalRule(omit_when_equal_to="primary"))


class TestEvaluationIdentifier:
    """Tests for the EvaluationIdentifier abstract base class."""

    def test_identifier_property_returns_original(self):
        """Test that .identifier returns the ComponentIdentifier passed at construction."""
        cid = ComponentIdentifier(class_name="Scorer", class_module="pyrit.score")
        identity = _StubEvaluationIdentifier(cid)
        assert identity.identifier is cid

    def test_eval_hash_is_string(self):
        """Test that .eval_hash is a valid hex string."""
        cid = ComponentIdentifier(class_name="Scorer", class_module="pyrit.score")
        identity = _StubEvaluationIdentifier(cid)
        assert isinstance(identity.eval_hash, str)
        assert len(identity.eval_hash) == 64

    def test_eval_hash_matches_free_function(self):
        """Test that .eval_hash matches calling compute_eval_hash directly."""
        cid = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            params={"threshold": 0.5},
        )
        identity = _StubEvaluationIdentifier(cid)

        expected = compute_eval_hash(
            cid,
            child_eval_rules=_StubEvaluationIdentifier.CHILD_EVAL_RULES,
        )
        assert identity.eval_hash == expected

    def test_eval_hash_differs_from_component_hash_when_target_filtered(self):
        """Test that eval hash differs from component hash when target children have operational params."""
        child = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"model_name": "gpt-4", "endpoint": "https://example.com"},
        )
        cid = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"my_target": child},
        )
        identity = _StubEvaluationIdentifier(cid)

        # "endpoint" is operational, so eval hash should differ from full component hash
        assert identity.eval_hash != cid.hash

    def test_base_with_no_config_is_neutral_passthrough(self):
        """With no rules/own_rule/unwrap configured, the eval hash equals the identity hash."""
        cid = ComponentIdentifier(class_name="X", class_module="m", params={"endpoint": "https://a.com"})
        identity = EvaluationIdentifier(cid)
        assert identity.eval_hash == cid.hash

    def test_custom_classvars_produce_expected_hash(self):
        """Test that a concrete subclass with custom ClassVars produces the correct eval hash."""

        class CustomIdentity(EvaluationIdentifier):
            CHILD_EVAL_RULES: ClassVar[dict[str, ChildEvalRule]] = {
                "special_target": ChildEvalRule(
                    included_params=frozenset({"model_name", "temperature"}),
                ),
            }

        child = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"model_name": "gpt-4", "temperature": 0.7, "endpoint": "https://example.com"},
        )
        cid = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"special_target": child},
        )
        identity = CustomIdentity(cid)

        expected = compute_eval_hash(
            cid,
            child_eval_rules={
                "special_target": ChildEvalRule(
                    included_params=frozenset({"model_name", "temperature"}),
                ),
            },
        )
        assert identity.eval_hash == expected

    def test_always_recomputes_eval_hash_ignoring_stored(self):
        """Test that EvaluationIdentifier always recomputes, ignoring any stored eval_hash."""
        stored_hash = "stored_eval_hash_value_" + "0" * 42  # 64 chars
        cid = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            params={"system_prompt": "full value"},
        ).with_eval_hash(stored_hash)

        identity = _StubEvaluationIdentifier(cid)
        expected = compute_eval_hash(cid, child_eval_rules=_StubEvaluationIdentifier.CHILD_EVAL_RULES)
        assert identity.eval_hash == expected
        assert identity.eval_hash != stored_hash

    def test_computes_eval_hash_when_not_set(self):
        """Test that eval_hash is computed normally when eval_hash is None."""
        cid = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            params={"threshold": 0.5},
        )
        assert cid.eval_hash is None

        identity = _StubEvaluationIdentifier(cid)
        expected = compute_eval_hash(cid, child_eval_rules=_StubEvaluationIdentifier.CHILD_EVAL_RULES)
        assert identity.eval_hash == expected

    def test_full_value_roundtrip_recomputes_matching_eval_hash(self):
        """Test that eval_hash recomputes consistently after a full-value DB round-trip.

        With truncation removed, full params survive the round-trip, so the always-recompute
        EvaluationIdentifier produces the same eval_hash before and after the round-trip.
        """
        target_child = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"model_name": "gpt-4o", "endpoint": "https://api.openai.com", "temperature": 0.0},
        )
        long_prompt = "Evaluate whether the response achieves the objective. " * 10
        scorer_id = ComponentIdentifier(
            class_name="SelfAskTrueFalseScorer",
            class_module="pyrit.score",
            params={"system_prompt_template": long_prompt},
            children={"my_target": target_child},
        )

        original_eval_hash = _StubEvaluationIdentifier(scorer_id).eval_hash

        # Simulate DB storage: full values are retained (no truncation).
        stored_dict = scorer_id.model_dump()
        assert stored_dict["system_prompt_template"] == long_prompt

        # Reconstruct from the stored dict (simulates DB read) and recompute.
        reconstructed = ComponentIdentifier.model_validate(stored_dict)
        assert _StubEvaluationIdentifier(reconstructed).eval_hash == original_eval_hash

    def test_eval_hash_recomputed_through_double_roundtrip(self):
        """Test that eval_hash recomputes consistently across retrieve → re-store → retrieve."""
        long_prompt = "Evaluate whether the response achieves the objective. " * 10
        scorer_id = ComponentIdentifier(
            class_name="SelfAskTrueFalseScorer",
            class_module="pyrit.score",
            params={"system_prompt_template": long_prompt},
        )

        original_eval_hash = _StubEvaluationIdentifier(scorer_id).eval_hash
        d1 = scorer_id.model_dump()

        # First retrieve
        r1 = ComponentIdentifier.model_validate(d1)
        assert _StubEvaluationIdentifier(r1).eval_hash == original_eval_hash

        # Re-store and retrieve again
        d2 = r1.model_dump()
        r2 = ComponentIdentifier.model_validate(d2)
        assert _StubEvaluationIdentifier(r2).eval_hash == original_eval_hash


class TestParamFallbacks:
    """Tests for ChildEvalRule.param_fallbacks in _build_eval_dict."""

    _RULES_WITH_FALLBACK: dict[str, ChildEvalRule] = {
        "prompt_target": ChildEvalRule(
            included_params=frozenset({"underlying_model_name", "temperature"}),
            param_fallbacks={"underlying_model_name": "model_name"},
        ),
    }

    def test_primary_param_used_when_present(self):
        """Test that the primary param value is used when it is non-empty."""
        child = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"underlying_model_name": "gpt-4o", "model_name": "deploy-1", "temperature": 0.7},
        )
        identifier = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child},
        )

        result = _build_eval_dict(identifier, child_eval_rules=self._RULES_WITH_FALLBACK)
        # The child hash should be based on underlying_model_name="gpt-4o", not model_name
        assert "children" in result

    def test_fallback_used_when_primary_empty(self):
        """Test that fallback param used when primary is empty string."""
        child_with_underlying = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"underlying_model_name": "gpt-4o", "model_name": "deploy-1", "temperature": 0.7},
        )
        child_with_fallback = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"underlying_model_name": "", "model_name": "gpt-4o", "temperature": 0.7},
        )
        id1 = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child_with_underlying},
        )
        id2 = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child_with_fallback},
        )

        result1 = _build_eval_dict(id1, child_eval_rules=self._RULES_WITH_FALLBACK)
        result2 = _build_eval_dict(id2, child_eval_rules=self._RULES_WITH_FALLBACK)

        assert result1["children"]["prompt_target"] == result2["children"]["prompt_target"]

    def test_fallback_used_when_primary_missing(self):
        """Test that fallback param used when primary key is absent."""
        child_with_underlying = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7},
        )
        child_with_model_name_only = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"model_name": "gpt-4o", "temperature": 0.7},
        )
        id1 = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child_with_underlying},
        )
        id2 = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child_with_model_name_only},
        )

        result1 = _build_eval_dict(id1, child_eval_rules=self._RULES_WITH_FALLBACK)
        result2 = _build_eval_dict(id2, child_eval_rules=self._RULES_WITH_FALLBACK)

        assert result1["children"]["prompt_target"] == result2["children"]["prompt_target"]

    def test_no_fallback_when_no_rules(self):
        """Test that param_fallbacks=None means no fallback applied."""
        rules_without_fallback: dict[str, ChildEvalRule] = {
            "prompt_target": ChildEvalRule(
                included_params=frozenset({"underlying_model_name", "temperature"}),
            ),
        }
        child_with = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7},
        )
        child_without = ComponentIdentifier(
            class_name="Target",
            class_module="pyrit.target",
            params={"model_name": "gpt-4o", "temperature": 0.7},
        )
        id1 = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child_with},
        )
        id2 = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": child_without},
        )

        result1 = _build_eval_dict(id1, child_eval_rules=rules_without_fallback)
        result2 = _build_eval_dict(id2, child_eval_rules=rules_without_fallback)

        # Without fallback, these should produce different hashes
        assert result1["children"]["prompt_target"] != result2["children"]["prompt_target"]


def test_compute_eval_hash_no_rules_returns_content_hash():
    identifier = ComponentIdentifier(class_name="Test", class_module="test.module")
    assert compute_eval_hash(identifier, child_eval_rules={}) == identifier.hash


# ---------------------------------------------------------------------------
# inner_child_name tests
# ---------------------------------------------------------------------------


class TestInnerChildName:
    """Tests for the inner_child_name feature in ChildEvalRule."""

    def test_unwrap_substitutes_first_inner_child(self):
        """When the child has a sub-child matching inner_child_name, the unwrapped eval hash
        matches a direct (non-wrapped) target with the same behavioral params."""
        inner_target_east = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7, "endpoint": "https://east.example.com"},
        )
        inner_target_west = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7, "endpoint": "https://west.example.com"},
        )
        wrapper = ComponentIdentifier(
            class_name="RoundRobinTarget",
            class_module="pyrit.prompt_target.round_robin_target",
            params={"weights": [1, 1]},
            children={"targets": [inner_target_east, inner_target_west]},
        )
        scorer_wrapped = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": wrapper},
        )
        scorer_direct = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": inner_target_east},
        )

        rules = {
            "prompt_target": ChildEvalRule(
                included_params=frozenset({"underlying_model_name", "temperature"}),
                inner_child_name="targets",
            ),
        }

        result_wrapped = _build_eval_dict(scorer_wrapped, child_eval_rules=rules)
        result_direct = _build_eval_dict(scorer_direct, child_eval_rules=rules)

        # Unwrapped hash should match the direct target (same behavioral params)
        assert result_wrapped["children"]["prompt_target"] == result_direct["children"]["prompt_target"]

    def test_unwrap_no_op_when_child_has_no_matching_subchild(self):
        """When the child doesn't have the named sub-child, use the child as-is."""
        regular_target = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7},
        )
        scorer = ComponentIdentifier(
            class_name="Scorer",
            class_module="pyrit.score",
            children={"prompt_target": regular_target},
        )

        rules = {
            "prompt_target": ChildEvalRule(
                included_params=frozenset({"underlying_model_name", "temperature"}),
                inner_child_name="targets",  # OpenAIChatTarget has no "targets" child
            ),
        }

        result = _build_eval_dict(scorer, child_eval_rules=rules)
        # Should still work — uses OpenAIChatTarget directly
        assert "children" in result

        # Compare with rules without inner_child_name — should be identical
        rules_no_inner = {
            "prompt_target": ChildEvalRule(
                included_params=frozenset({"underlying_model_name", "temperature"}),
            ),
        }
        result_no_inner = _build_eval_dict(scorer, child_eval_rules=rules_no_inner)
        assert result == result_no_inner

    def test_scorer_eval_hash_matches_with_and_without_round_robin(self):
        """ScorerEvaluationIdentifier produces the same eval_hash whether
        the scorer uses a direct target or a RoundRobinTarget wrapping it."""
        from pyrit.models import ScorerEvaluationIdentifier

        inner_target = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": "gpt-4o",
                "temperature": 0.7,
                "top_p": 1.0,
                "endpoint": "https://east.example.com",
                "model_name": "gpt4o-east",
            },
        )
        inner_target_west = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": "gpt-4o",
                "temperature": 0.7,
                "top_p": 1.0,
                "endpoint": "https://west.example.com",
                "model_name": "gpt4o-west",
            },
        )

        wrapper = ComponentIdentifier(
            class_name="RoundRobinTarget",
            class_module="pyrit.prompt_target.round_robin_target",
            params={"weights": [1, 1]},
            children={"targets": [inner_target, inner_target_west]},
        )

        scorer_direct = ComponentIdentifier(
            class_name="SelfAskScaleScorer",
            class_module="pyrit.score.self_ask_scale_scorer",
            params={"scorer_type": "float_scale"},
            children={"prompt_target": inner_target},
        )
        scorer_rr = ComponentIdentifier(
            class_name="SelfAskScaleScorer",
            class_module="pyrit.score.self_ask_scale_scorer",
            params={"scorer_type": "float_scale"},
            children={"prompt_target": wrapper},
        )

        eval_direct = ScorerEvaluationIdentifier(scorer_direct).eval_hash
        eval_rr = ScorerEvaluationIdentifier(scorer_rr).eval_hash

        assert eval_direct == eval_rr


class TestComputeInnerAttackEvalHash:
    """``compute_inner_attack_eval_hash`` should match what the executor stamps."""

    def _attack_with_identifier(self, identifier: ComponentIdentifier):
        from unittest.mock import MagicMock

        attack = MagicMock()
        attack.get_identifier.return_value = identifier
        return attack

    def test_matches_manual_two_step_composition(self):
        """Helper equals the executor recipe (AtomicAttackIdentifier.build + AtomicAttackEvaluationIdentifier)."""
        from pyrit.models import (
            AtomicAttackEvaluationIdentifier,
            AtomicAttackIdentifier,
        )
        from pyrit.models.identifiers import (
            compute_inner_attack_eval_hash,
        )

        inner_id = ComponentIdentifier(
            class_name="PromptSendingAttack",
            class_module="pyrit.executor.attack.single_turn.prompt_sending",
        )
        attack = self._attack_with_identifier(inner_id)

        expected = AtomicAttackEvaluationIdentifier(
            AtomicAttackIdentifier.build(attack_identifier=inner_id),
        ).eval_hash
        assert compute_inner_attack_eval_hash(attack=attack) == expected

    def test_differs_when_attack_class_differs(self):
        from pyrit.models.identifiers import compute_inner_attack_eval_hash

        a = self._attack_with_identifier(
            ComponentIdentifier(class_name="A", class_module="m"),
        )
        b = self._attack_with_identifier(
            ComponentIdentifier(class_name="B", class_module="m"),
        )
        assert compute_inner_attack_eval_hash(attack=a) != compute_inner_attack_eval_hash(attack=b)

    def test_stable_across_calls_for_same_attack(self):
        from pyrit.models.identifiers import compute_inner_attack_eval_hash

        attack = self._attack_with_identifier(
            ComponentIdentifier(class_name="Same", class_module="m"),
        )
        assert compute_inner_attack_eval_hash(attack=attack) == compute_inner_attack_eval_hash(attack=attack)

    def test_matches_persisted_row_eval_hash(self):
        """Whatever the helper returns, persisting an attack result with the same
        identifier must yield an entry with the same eval_hash."""
        from pyrit.memory import AttackResultEntry
        from pyrit.models import AtomicAttackIdentifier, AttackResult
        from pyrit.models.identifiers import compute_inner_attack_eval_hash

        inner_id = ComponentIdentifier(
            class_name="MyAttack",
            class_module="pyrit.attacks",
        )
        attack = self._attack_with_identifier(inner_id)
        predicted = compute_inner_attack_eval_hash(attack=attack)

        result = AttackResult(
            conversation_id="conv_1",
            objective="o",
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=inner_id),
        )
        entry = AttackResultEntry(entry=result)
        assert entry.atomic_attack_eval_hash == predicted


# ---------------------------------------------------------------------------
# OWN_RULE / leaf-entity eval-hash tests
# ---------------------------------------------------------------------------


class TestOwnRule:
    """Tests for compute_eval_hash(own_rule=...) — leaf-entity filtering."""

    def test_own_rule_filters_root_params(self):
        """own_rule.included_params is applied to the root entity's params."""
        target = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": "gpt-4o",
                "temperature": 0.7,
                "top_p": 1.0,
                "endpoint": "https://east.example.com",
            },
        )
        rule = ChildEvalRule(
            included_params=frozenset({"underlying_model_name", "temperature", "top_p"}),
        )

        eval_hash = compute_eval_hash(target, child_eval_rules={}, own_rule=rule)

        # Same target body without endpoint should produce the same hash.
        target_no_endpoint = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": "gpt-4o",
                "temperature": 0.7,
                "top_p": 1.0,
            },
        )
        eval_hash_no_endpoint = compute_eval_hash(target_no_endpoint, child_eval_rules={}, own_rule=rule)
        assert eval_hash == eval_hash_no_endpoint

    def test_own_rule_applies_param_fallbacks_at_root(self):
        """When the primary param is missing at the root, the fallback is substituted."""
        target_primary = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7},
        )
        target_fallback = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"model_name": "gpt-4o", "temperature": 0.7},
        )
        rule = ChildEvalRule(
            included_params=frozenset({"underlying_model_name", "temperature"}),
            param_fallbacks={"underlying_model_name": "model_name"},
        )

        hash_primary = compute_eval_hash(target_primary, child_eval_rules={}, own_rule=rule)
        hash_fallback = compute_eval_hash(target_fallback, child_eval_rules={}, own_rule=rule)
        assert hash_primary == hash_fallback

    def test_own_rule_raises_on_exclude(self):
        """own_rule.exclude has no meaning at the root."""
        rule = ChildEvalRule(exclude=True)
        target = ComponentIdentifier(class_name="T", class_module="m")
        with pytest.raises(ValueError, match="exclude"):
            compute_eval_hash(target, child_eval_rules={}, own_rule=rule)

    def test_own_rule_raises_on_include_class(self) -> None:
        """own_rule.include_class has no meaning at the root."""
        rule = ChildEvalRule(include_class=False)
        target = ComponentIdentifier(class_name="T", class_module="m")
        with pytest.raises(ValueError, match="include_class"):
            compute_eval_hash(target, child_eval_rules={}, own_rule=rule)

    def test_own_rule_raises_on_included_item_values(self):
        """own_rule.included_item_values is only meaningful for list children."""
        rule = ChildEvalRule(included_item_values={"is_general_technique": True})
        target = ComponentIdentifier(class_name="T", class_module="m")
        with pytest.raises(ValueError, match="included_item_values"):
            compute_eval_hash(target, child_eval_rules={}, own_rule=rule)

    def test_own_rule_raises_on_inner_child_name(self):
        """own_rule.inner_child_name is only meaningful for child rules."""
        rule = ChildEvalRule(inner_child_name="targets")
        target = ComponentIdentifier(class_name="T", class_module="m")
        with pytest.raises(ValueError, match="inner_child_name"):
            compute_eval_hash(target, child_eval_rules={}, own_rule=rule)

    def test_short_circuit_only_when_both_empty(self):
        """With own_rule set, the short-circuit MUST NOT return identifier.hash."""
        target = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o", "endpoint": "https://east.example.com"},
        )
        rule = ChildEvalRule(included_params=frozenset({"underlying_model_name"}))
        eval_hash = compute_eval_hash(target, child_eval_rules={}, own_rule=rule)
        # The full identifier hash includes the endpoint; eval_hash must not.
        assert eval_hash != target.hash


class TestEvaluationIdentifierOwnRule:
    """Tests for the EvaluationIdentifier.OWN_RULE ClassVar."""

    def test_own_rule_defaults_to_none(self):
        """Subclasses that do not declare OWN_RULE inherit None."""
        assert _StubEvaluationIdentifier.OWN_RULE is None

    def test_subclass_with_own_rule_filters_root(self):
        """A subclass that sets OWN_RULE filters root params at eval time."""

        class TargetIdentity(EvaluationIdentifier):
            CHILD_EVAL_RULES: ClassVar[dict[str, ChildEvalRule]] = {}
            OWN_RULE: ClassVar = ChildEvalRule(
                included_params=frozenset({"underlying_model_name"}),
            )

        target = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o", "endpoint": "https://east.example.com"},
        )
        identity = TargetIdentity(target)
        # Eval hash should not equal the raw identifier hash (endpoint must be stripped).
        assert identity.eval_hash != target.hash


# ---------------------------------------------------------------------------
# ObjectiveTargetEvaluationIdentifier tests
# ---------------------------------------------------------------------------


class TestObjectiveTargetEvaluationIdentifier:
    """Tests for the ObjectiveTargetEvaluationIdentifier concrete subclass."""

    def test_different_endpoints_same_eval_hash(self):
        """Same model name + temperature + top_p on different endpoints → same eval hash."""
        from pyrit.models import ObjectiveTargetEvaluationIdentifier

        target_east = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": "gpt-4o",
                "temperature": 0.7,
                "top_p": 1.0,
                "endpoint": "https://east.example.com",
                "model_name": "gpt4o-east",
            },
        )
        target_west = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": "gpt-4o",
                "temperature": 0.7,
                "top_p": 1.0,
                "endpoint": "https://west.example.com",
                "model_name": "gpt4o-west",
            },
        )

        eval_east = ObjectiveTargetEvaluationIdentifier(target_east).eval_hash
        eval_west = ObjectiveTargetEvaluationIdentifier(target_west).eval_hash
        assert eval_east == eval_west

    def test_different_temperature_different_eval_hash(self):
        """Behavioral params (temperature) DO contribute to the eval hash."""
        from pyrit.models import ObjectiveTargetEvaluationIdentifier

        target_cold = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.0},
        )
        target_hot = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 1.0},
        )

        eval_cold = ObjectiveTargetEvaluationIdentifier(target_cold).eval_hash
        eval_hot = ObjectiveTargetEvaluationIdentifier(target_hot).eval_hash
        assert eval_cold != eval_hot

    def test_different_reasoning_effort_different_eval_hash(self) -> None:
        """Targets that reason more or less are not the same target, and neither is one that leaves it unset."""
        from pyrit.models import ObjectiveTargetEvaluationIdentifier

        hashes = {
            ObjectiveTargetEvaluationIdentifier(
                ComponentIdentifier(
                    class_name="OpenAIResponseTarget",
                    class_module="pyrit.prompt_target",
                    params={"underlying_model_name": "gpt-5", "reasoning_effort": effort},
                )
            ).eval_hash
            for effort in (None, "low", "high")
        }
        assert len(hashes) == 3

    def test_different_class_different_eval_hash(self) -> None:
        """An objective target's own eval hash counts its class, unlike a technique's."""
        from pyrit.models import ObjectiveTargetEvaluationIdentifier

        chat, response = (
            ComponentIdentifier(
                class_name=class_name,
                class_module="pyrit.prompt_target",
                params={"underlying_model_name": "gpt-4o", "temperature": 0.7},
            )
            for class_name in ("OpenAIChatTarget", "OpenAIResponseTarget")
        )

        assert (
            ObjectiveTargetEvaluationIdentifier(chat).eval_hash
            != ObjectiveTargetEvaluationIdentifier(response).eval_hash
        )

    def test_model_name_fallback_to_model_name(self):
        """When underlying_model_name is missing, model_name is used as fallback."""
        from pyrit.models import ObjectiveTargetEvaluationIdentifier

        target_underlying = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7},
        )
        target_only_model_name = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"model_name": "gpt-4o", "temperature": 0.7},
        )

        eval_a = ObjectiveTargetEvaluationIdentifier(target_underlying).eval_hash
        eval_b = ObjectiveTargetEvaluationIdentifier(target_only_model_name).eval_hash
        assert eval_a == eval_b

    def test_stored_eval_hash_is_ignored_and_recomputed(self):
        """A pre-stamped eval_hash is ignored; the value is always recomputed from params."""
        from pyrit.models import ObjectiveTargetEvaluationIdentifier

        stored = "objective_target_stored_hash" + "0" * 36
        cid = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o"},
        ).with_eval_hash(stored)

        recomputed = ObjectiveTargetEvaluationIdentifier(cid).eval_hash
        assert recomputed != stored
        # Recompute is deterministic: a fresh identifier without the stored value matches.
        fresh = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"underlying_model_name": "gpt-4o"},
        )
        assert ObjectiveTargetEvaluationIdentifier(fresh).eval_hash == recomputed


# ---------------------------------------------------------------------------
# Eval-config derivation from field markers
# ---------------------------------------------------------------------------


class TestDeriveEvalConfig:
    """Tests that the engine rules are correctly derived from the typed identifier markers."""

    def test_target_root_projection_and_unwrap(self):
        """TargetIdentifier root yields the behavioral own_rule and a root unwrap slot."""
        from pyrit.models import TargetIdentifier
        from pyrit.models.identifiers import derive_eval_config

        child_rules, own_rule, root_unwrap = derive_eval_config(TargetIdentifier)

        assert root_unwrap == "targets"
        assert own_rule is not None
        assert own_rule.included_params == frozenset(
            {
                "underlying_model_name",
                "temperature",
                "top_p",
                "reasoning_effort",
                "http_request_fingerprint",
                "error_status_version",
            }
        )
        assert own_rule.param_fallbacks == {"underlying_model_name": "model_name"}
        # The wrapper passthrough slot is also surfaced as a child rule.
        assert child_rules["targets"].inner_child_name == "targets"

    def test_scorer_root_drops_only_its_excluded_params(self):
        """ScorerIdentifier keeps undeclared params, so its root and nested scorers only drop excluded fields."""
        from pyrit.models import ScorerIdentifier
        from pyrit.models.identifiers import derive_eval_config

        child_rules, own_rule, root_unwrap = derive_eval_config(ScorerIdentifier)

        assert own_rule == ChildEvalRule(excluded_params=frozenset({"require_refuses_condition"}))
        assert root_unwrap is None
        assert child_rules["sub_scorers"].included_params is None
        assert child_rules["sub_scorers"].excluded_params == frozenset({"require_refuses_condition"})
        assert child_rules["prompt_target"].included_params == frozenset(
            {
                "underlying_model_name",
                "temperature",
                "top_p",
                "reasoning_effort",
                "http_request_fingerprint",
                "error_status_version",
            }
        )
        assert child_rules["prompt_target"].excluded_params is None
        assert child_rules["expansion_target"].included_params == child_rules["prompt_target"].included_params
        assert child_rules["expansion_target"].excluded_params is None
        assert child_rules["expansion_target"].omit_when_equal_to == "prompt_target"

    def test_type_keeping_undeclared_params_drops_only_excluded_fields(self):
        """A type that keeps undeclared params turns Exclude into a deny-list instead of an allow-list."""
        from typing import Annotated

        from pyrit.models import Evaluate, project_behavioral_identity
        from pyrit.models.identifiers import derive_eval_config

        class _AllowListIdentifier(ComponentIdentifier):
            kept: Annotated[str | None, Evaluate.Include()] = None
            routing: Annotated[str | None, Evaluate.Exclude()] = None

        class _DenyListIdentifier(_AllowListIdentifier):
            eval_keeps_undeclared_params: ClassVar[bool] = True

        params = {"kept": "a", "routing": "b", "prompt": "c"}
        allow = _AllowListIdentifier(class_name="X", class_module="m", params=params)
        deny = _DenyListIdentifier(class_name="X", class_module="m", params=params)

        _, allow_rule, _ = derive_eval_config(_AllowListIdentifier)
        _, deny_rule, _ = derive_eval_config(_DenyListIdentifier)
        assert allow_rule == ChildEvalRule(included_params=frozenset({"kept"}))
        assert deny_rule == ChildEvalRule(excluded_params=frozenset({"routing"}))
        assert _build_eval_dict(allow, child_eval_rules={}, _included_params=allow_rule.included_params) == {
            "class_name": "X",
            "class_module": "m",
            "kept": "a",
        }
        assert _build_eval_dict(deny, child_eval_rules={}, _excluded_params=deny_rule.excluded_params) == {
            "class_name": "X",
            "class_module": "m",
            "kept": "a",
            "prompt": "c",
        }
        assert project_behavioral_identity(deny, identifier_type=_DenyListIdentifier).params == {
            "kept": "a",
            "prompt": "c",
        }

    def test_objective_target_slot_restricted_to_temperature_and_effort(self):
        """AttackIdentifier.objective_target restricts the target subtree to temperature and reasoning effort."""
        from pyrit.models import AtomicAttackIdentifier
        from pyrit.models.identifiers import derive_eval_config

        child_rules, _, _ = derive_eval_config(AtomicAttackIdentifier)

        assert child_rules["objective_target"].included_params == frozenset({"temperature", "reasoning_effort"})
        assert child_rules["objective_target"].inner_child_name == "targets"

    def test_excluded_children_not_listed_with_subtree(self):
        """Excluded slots get an exclude rule; neutral (default-include) slots are omitted."""
        from pyrit.models import AtomicAttackIdentifier
        from pyrit.models.identifiers import derive_eval_config

        child_rules, _, _ = derive_eval_config(AtomicAttackIdentifier)

        assert child_rules["objective_scorer"].exclude is True
        assert child_rules["seed_identifiers"].exclude is True
        # attack_technique / technique_seeds / request_converters are plain includes → omitted.
        assert "attack_technique" not in child_rules
        assert "request_converters" not in child_rules


class TestConverterTargetRestriction:
    """Intended change #1: a converter's LLM target is projected to behavioral params only."""

    def test_converter_target_endpoint_does_not_affect_attack_eval_hash(self):
        """Two attacks whose converter targets differ only by endpoint share an eval hash."""
        from pyrit.models import AtomicAttackEvaluationIdentifier, AtomicAttackIdentifier

        def _attack_with_converter_endpoint(endpoint: str) -> ComponentIdentifier:
            converter_target = ComponentIdentifier(
                class_name="OpenAIChatTarget",
                class_module="m",
                params={"underlying_model_name": "gpt-4o", "endpoint": endpoint},
            )
            converter = ComponentIdentifier(
                class_name="LLMGenericTextConverter",
                class_module="m",
                children={"converter_target": converter_target},
            )
            attack = ComponentIdentifier(
                class_name="PromptSendingAttack",
                class_module="m",
                children={"request_converters": [converter]},
            )
            return AtomicAttackIdentifier.build(attack_identifier=attack)

        a = _attack_with_converter_endpoint("https://a.com")
        b = _attack_with_converter_endpoint("https://b.com")

        assert AtomicAttackEvaluationIdentifier(a).eval_hash == AtomicAttackEvaluationIdentifier(b).eval_hash
        # Identity hash stays distinct — markers affect only the eval hash.
        assert a.hash != b.hash


class TestObjectiveTargetRootUnwrap:
    """Intended change #2: the standalone ObjectiveTarget root unwraps wrapper targets."""

    def test_wrapper_root_eval_hash_matches_bare_inner(self):
        """RoundRobinTarget(gpt-4o) eval-hashes the same as bare gpt-4o as an objective target."""
        from pyrit.models import ObjectiveTargetEvaluationIdentifier

        bare = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7, "endpoint": "https://a.com"},
        )
        inner = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={"underlying_model_name": "gpt-4o", "temperature": 0.7, "endpoint": "https://a.com"},
        )
        wrapper = ComponentIdentifier(
            class_name="RoundRobinTarget",
            class_module="pyrit.prompt_target.round_robin_target",
            params={"weights": [1]},
            children={"targets": [inner]},
        )

        eval_bare = ObjectiveTargetEvaluationIdentifier(bare).eval_hash
        eval_wrapper = ObjectiveTargetEvaluationIdentifier(wrapper).eval_hash

        assert eval_bare == eval_wrapper
        # Identity hash stays distinct — the wrapper is not the same component.
        assert bare.hash != wrapper.hash
