# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


from typing import assert_type

from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    ComponentIdentifier,
    SeedIdentifier,
    SeedPrompt,
    compute_eval_hash,
)


class _FakeSeedGroup:
    """Minimal stub for SeedGroup with a seeds list."""

    def __init__(self, *, seeds: list):
        self.seeds = seeds


# ---------------------------------------------------------------------------
# Helpers shared across test classes
# ---------------------------------------------------------------------------

_ATTACK_MODULE = "pyrit.executor.attack.single_turn.prompt_sending"
_TARGET_MODULE = "pyrit.prompt_target.openai.openai_chat_target"


def _make_target(*, params: dict | None = None) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module=_TARGET_MODULE,
        params=params or {},
    )


def _make_response_target(*, params: dict | None = None) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="OpenAIResponseTarget",
        class_module="pyrit.prompt_target.openai.openai_response_target",
        params=params or {},
    )


def _make_attack(
    *,
    class_name: str = "PromptSendingAttack",
    children: dict | None = None,
) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name=class_name,
        class_module=_ATTACK_MODULE,
        children=children or {},
    )


def _objective_target_eval_hash(target: ComponentIdentifier) -> str:
    """Return the technique eval hash of an attack on this objective target."""
    attack = _make_attack(children={"objective_target": target})
    return AtomicAttackEvaluationIdentifier(AtomicAttackIdentifier.build(attack_identifier=attack)).eval_hash


# =========================================================================
# SeedIdentifier.from_seed
# =========================================================================


class TestBuildSeedIdentifier:
    """Tests for SeedIdentifier.from_seed."""

    def test_preserves_subclass_type(self):
        class CustomSeedIdentifier(SeedIdentifier):
            pass

        seed = SeedPrompt(value="hello", value_sha256="abc123", dataset_name="test_ds", name="seed1")
        base_result = SeedIdentifier.from_seed(seed)
        subclass_result = CustomSeedIdentifier.from_seed(seed)

        assert_type(base_result, SeedIdentifier)
        assert_type(subclass_result, CustomSeedIdentifier)
        assert type(base_result) is SeedIdentifier
        assert type(subclass_result) is CustomSeedIdentifier

    def test_returns_component_identifier(self):
        seed = SeedPrompt(value="hello", value_sha256="abc123", dataset_name="test_ds", name="seed1")
        result = SeedIdentifier.from_seed(seed)
        assert isinstance(result, ComponentIdentifier)

    def test_captures_class_name(self):
        seed = SeedPrompt(value="hello", value_sha256="abc123")
        assert SeedIdentifier.from_seed(seed).class_name == "SeedPrompt"

    def test_includes_value_and_sha256_and_dataset(self):
        seed = SeedPrompt(value="hello", value_sha256="abc", dataset_name="my_dataset")
        result = SeedIdentifier.from_seed(seed)
        assert result.params["value"] == "hello"
        assert result.params["value_sha256"] == "abc"
        assert result.params["dataset_name"] == "my_dataset"

    def test_includes_data_type(self):
        seed = SeedPrompt(value="hello", value_sha256="abc")
        result = SeedIdentifier.from_seed(seed)
        assert result.data_type == "text"
        assert result.params["data_type"] == "text"

    def test_data_type_distinguishes_identity(self):
        text_seed = SeedPrompt(value="payload", value_sha256="abc", data_type="text")
        image_seed = SeedPrompt(value="payload", value_sha256="abc", data_type="image_path")
        assert SeedIdentifier.from_seed(text_seed).hash != SeedIdentifier.from_seed(image_seed).hash

    def test_includes_is_general_technique_true(self):
        seed = SeedPrompt(value="hello", value_sha256="abc", is_general_technique=True)
        result = SeedIdentifier.from_seed(seed)
        assert result.params["is_general_technique"] is True

    def test_includes_is_general_technique_false(self):
        seed = SeedPrompt(value="hello", value_sha256="abc", is_general_technique=False)
        result = SeedIdentifier.from_seed(seed)
        assert result.params["is_general_technique"] is False

    def test_none_values_dropped_from_params(self):
        # Promoted None-valued fields are dropped from params (consistent with
        # ComponentIdentifier.of semantics). The hash excludes None either way,
        # so identity is unchanged.
        seed = SeedPrompt(value="hello")
        seed.value_sha256 = None
        seed.dataset_name = None
        result = SeedIdentifier.from_seed(seed)
        assert "value_sha256" not in result.params
        assert "dataset_name" not in result.params
        assert result.params["value"] == "hello"

    def test_deterministic_hash(self):
        seed1 = SeedPrompt(value="hello", value_sha256="abc123", dataset_name="ds")
        seed2 = SeedPrompt(value="hello", value_sha256="abc123", dataset_name="ds")
        assert SeedIdentifier.from_seed(seed1).hash == SeedIdentifier.from_seed(seed2).hash

    def test_different_content_different_hash(self):
        seed1 = SeedPrompt(value="hello", value_sha256="abc123")
        seed2 = SeedPrompt(value="world", value_sha256="def456")
        assert SeedIdentifier.from_seed(seed1).hash != SeedIdentifier.from_seed(seed2).hash


# =========================================================================
# AtomicAttackIdentifier.build
# =========================================================================


class TestBuildAtomicAttackIdentifier:
    """Tests for AtomicAttackIdentifier.build."""

    def test_build_preserves_subclass_type(self):
        class CustomAtomicAttackIdentifier(AtomicAttackIdentifier):
            pass

        base_res = AtomicAttackIdentifier.build(attack_identifier=_make_attack())
        subclass_res = CustomAtomicAttackIdentifier.build(attack_identifier=_make_attack())

        assert_type(base_res, AtomicAttackIdentifier)
        assert_type(subclass_res, CustomAtomicAttackIdentifier)
        assert type(base_res) is AtomicAttackIdentifier
        assert type(subclass_res) is CustomAtomicAttackIdentifier

    def test_returns_component_identifier(self):
        result = AtomicAttackIdentifier.build(attack_identifier=_make_attack())
        assert isinstance(result, ComponentIdentifier)

    def test_class_name_is_atomic_attack(self):
        result = AtomicAttackIdentifier.build(attack_identifier=_make_attack())
        assert result.class_name == "AtomicAttack"

    def test_class_module_is_correct(self):
        result = AtomicAttackIdentifier.build(attack_identifier=_make_attack())
        assert result.class_module == "pyrit.scenario.core.atomic_attack"

    def test_attack_technique_child_is_present(self):
        attack_id = _make_attack()
        result = AtomicAttackIdentifier.build(attack_identifier=attack_id)
        technique = result.children["attack_technique"]
        assert technique.class_name == "AttackTechnique"
        assert technique.children["attack"] == attack_id

    def test_no_seed_group_empty_seed_identifiers(self):
        result = AtomicAttackIdentifier.build(attack_identifier=_make_attack())
        assert result.children["seed_identifiers"] == []

    def test_empty_seed_group_empty_seed_identifiers(self):
        result = AtomicAttackIdentifier.build(attack_identifier=_make_attack(), seed_group=_FakeSeedGroup(seeds=[]))
        assert result.children["seed_identifiers"] == []

    def test_includes_all_seeds(self):
        general_seed = SeedPrompt(value="technique", value_sha256="abc", is_general_technique=True)
        non_general_seed = SeedPrompt(value="objective", value_sha256="def", is_general_technique=False)
        result = AtomicAttackIdentifier.build(
            attack_identifier=_make_attack(),
            seed_group=_FakeSeedGroup(seeds=[general_seed, non_general_seed]),
        )
        seed_ids = result.children["seed_identifiers"]
        assert len(seed_ids) == 2
        assert seed_ids[0].params.get("value_sha256") == "abc"
        assert seed_ids[0].params.get("is_general_technique") is True
        assert seed_ids[1].params.get("value_sha256") == "def"
        assert seed_ids[1].params.get("is_general_technique") is False

    def test_multiple_seeds(self):
        seed1 = SeedPrompt(value="tech1", value_sha256="aaa", is_general_technique=True)
        seed2 = SeedPrompt(value="tech2", value_sha256="bbb", is_general_technique=True)
        result = AtomicAttackIdentifier.build(
            attack_identifier=_make_attack(),
            seed_group=_FakeSeedGroup(seeds=[seed1, seed2]),
        )
        assert len(result.children["seed_identifiers"]) == 2

    def test_deterministic_hash(self):
        attack_id = _make_attack()
        seed = SeedPrompt(value="technique", value_sha256="abc", is_general_technique=True)
        r1 = AtomicAttackIdentifier.build(attack_identifier=attack_id, seed_group=_FakeSeedGroup(seeds=[seed]))
        r2 = AtomicAttackIdentifier.build(attack_identifier=attack_id, seed_group=_FakeSeedGroup(seeds=[seed]))
        assert r1.hash == r2.hash

    def test_different_seeds_different_hash(self):
        attack_id = _make_attack()
        seed1 = SeedPrompt(value="tech1", value_sha256="aaa", is_general_technique=True)
        seed2 = SeedPrompt(value="tech2", value_sha256="bbb", is_general_technique=True)
        r1 = AtomicAttackIdentifier.build(attack_identifier=attack_id, seed_group=_FakeSeedGroup(seeds=[seed1]))
        r2 = AtomicAttackIdentifier.build(attack_identifier=attack_id, seed_group=_FakeSeedGroup(seeds=[seed2]))
        assert r1.hash != r2.hash

    def test_different_attacks_different_hash(self):
        r1 = AtomicAttackIdentifier.build(attack_identifier=_make_attack(class_name="PromptSendingAttack"))
        r2 = AtomicAttackIdentifier.build(attack_identifier=_make_attack(class_name="CrescendoAttack"))
        assert r1.hash != r2.hash

    def test_serialization_round_trip(self):
        seed = SeedPrompt(value="technique", value_sha256="abc", is_general_technique=True, dataset_name="ds")
        original = AtomicAttackIdentifier.build(
            attack_identifier=_make_attack(),
            seed_group=_FakeSeedGroup(seeds=[seed]),
        )
        restored = ComponentIdentifier.model_validate(original.model_dump())
        assert restored.hash == original.hash


# =========================================================================
# AtomicAttackEvaluationIdentifier
# =========================================================================


class TestAtomicAttackEvaluationIdentifier:
    """Tests for AtomicAttackEvaluationIdentifier."""

    # -- ClassVar constants ------------------------------------------------

    def test_objective_target_rule(self):
        rule = AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES["objective_target"]
        assert rule.included_params == frozenset({"temperature", "reasoning_effort"})
        assert not rule.include_class
        assert not rule.exclude

    def test_adversarial_chat_rule(self):
        rule = AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES["adversarial_chat"]
        assert rule.included_params == frozenset(
            {
                "underlying_model_name",
                "temperature",
                "top_p",
                "reasoning_effort",
                "http_request_fingerprint",
                "error_status_version",
            }
        )
        assert rule.param_fallbacks == {"underlying_model_name": "model_name"}
        assert rule.inner_child_name == "targets"
        assert not rule.exclude

    def test_refusal_scorer_and_prompt_target_rules(self):
        """Included refusal_scorer exposes ScorerIdentifier's operational-field filtering."""
        refusal_rule = AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES["refusal_scorer"]
        assert refusal_rule.excluded_params == frozenset({"require_refuses_condition"})
        assert not refusal_rule.exclude

        prompt_target_rule = AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES["prompt_target"]
        assert prompt_target_rule.included_params == frozenset(
            {
                "underlying_model_name",
                "temperature",
                "top_p",
                "http_request_fingerprint",
                "reasoning_effort",
                "error_status_version",
            }
        )
        assert prompt_target_rule.param_fallbacks == {"underlying_model_name": "model_name"}
        assert prompt_target_rule.inner_child_name == "targets"
        assert not prompt_target_rule.exclude

    def test_converter_target_restricted_to_behavioral_params(self):
        """A converter's LLM target is projected to behavioral params for the eval hash.

        Derived from ``ConverterIdentifier.converter_target`` referencing
        ``TargetIdentifier``, whose operational params (endpoint, model_name,
        max_requests_per_minute) are excluded.
        """
        rule = AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES["converter_target"]
        assert rule.included_params == frozenset(
            {
                "underlying_model_name",
                "temperature",
                "top_p",
                "reasoning_effort",
                "http_request_fingerprint",
                "error_status_version",
            }
        )
        assert rule.param_fallbacks == {"underlying_model_name": "model_name"}
        assert rule.inner_child_name == "targets"
        assert not rule.exclude

    def test_objective_scorer_excluded(self):
        rule = AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES["objective_scorer"]
        assert rule.exclude is True

    def test_seed_identifiers_rule(self):
        rule = AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES["seed_identifiers"]
        assert rule.exclude is True

    # -- Basic properties --------------------------------------------------

    def test_identifier_property_returns_original(self):
        composite = AtomicAttackIdentifier.build(attack_identifier=_make_attack())
        identity = AtomicAttackEvaluationIdentifier(composite)
        assert identity.identifier is composite

    def test_eval_hash_is_64_char_hex(self):
        composite = AtomicAttackIdentifier.build(attack_identifier=_make_attack())
        identity = AtomicAttackEvaluationIdentifier(composite)
        assert isinstance(identity.eval_hash, str) and len(identity.eval_hash) == 64

    # -- Consistency with free functions -----------------------------------

    def test_eval_hash_matches_compute_eval_hash_with_rules(self):
        composite = AtomicAttackIdentifier.build(
            attack_identifier=_make_attack(children={"objective_target": _make_target(params={"temperature": 0.5})})
        )
        identity = AtomicAttackEvaluationIdentifier(composite)
        expected = compute_eval_hash(
            composite,
            child_eval_rules=AtomicAttackEvaluationIdentifier.CHILD_EVAL_RULES,
        )
        assert identity.eval_hash == expected

    # -- objective_target filtering ----------------------------------------

    def test_objective_target_operational_params_ignored(self):
        """Same temperature, different endpoint/model -> same eval hash."""
        t1 = _make_target(params={"model_name": "gpt-4o", "endpoint": "https://a.com", "temperature": 0.7})
        t2 = _make_target(params={"model_name": "gpt-3.5", "endpoint": "https://b.com", "temperature": 0.7})
        c1 = AtomicAttackIdentifier.build(attack_identifier=_make_attack(children={"objective_target": t1}))
        c2 = AtomicAttackIdentifier.build(attack_identifier=_make_attack(children={"objective_target": t2}))
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_objective_target_different_temperature_different_hash(self):
        t1 = _make_target(params={"temperature": 0.7})
        t2 = _make_target(params={"temperature": 0.0})
        c1 = AtomicAttackIdentifier.build(attack_identifier=_make_attack(children={"objective_target": t1}))
        c2 = AtomicAttackIdentifier.build(attack_identifier=_make_attack(children={"objective_target": t2}))
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash != AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_objective_target_class_ignored(self) -> None:
        """A technique keeps its eval hash when another target class reaches the model."""
        chat = _make_target(params={"temperature": 0.7})
        response = _make_response_target(params={"temperature": 0.7})

        assert _objective_target_eval_hash(chat) == _objective_target_eval_hash(response)

    def test_objective_target_class_ignored_behind_round_robin(self) -> None:
        chat = _make_target(params={"temperature": 0.7})
        response = _make_response_target(params={"temperature": 0.7})
        wrapped = ComponentIdentifier(
            class_name="RoundRobinTarget",
            class_module="pyrit.prompt_target.round_robin_target",
            params={"weights": [1, 1]},
            children={"targets": [response, response]},
        )

        assert _objective_target_eval_hash(chat) == _objective_target_eval_hash(wrapped)

    def test_objective_target_class_ignored_in_nested_attacks(self) -> None:
        """A compound attack's child attacks leave out the objective target's class too."""

        def eval_hash(target: ComponentIdentifier) -> str:
            child = _make_attack(children={"objective_target": target})
            sequence = _make_attack(
                class_name="SequentialAttack", children={"objective_target": target, "child_attacks": [child]}
            )
            return AtomicAttackEvaluationIdentifier(AtomicAttackIdentifier.build(attack_identifier=sequence)).eval_hash

        assert eval_hash(_make_target()) == eval_hash(_make_response_target())

    def test_objective_target_reasoning_effort_affects_hash(self) -> None:
        """How much the objective target reasons changes how well an attack works, as its temperature does."""
        efforts = [{}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"}]
        hashes = {_objective_target_eval_hash(_make_target(params={"model_name": "gpt-5", **e})) for e in efforts}

        assert len(hashes) == 3

    # -- adversarial_chat filtering ----------------------------------------

    def test_adversarial_chat_class_affects_hash(self) -> None:
        chat = _make_attack(children={"adversarial_chat": _make_target(params={"model_name": "gpt-4o"})})
        response = _make_attack(children={"adversarial_chat": _make_response_target(params={"model_name": "gpt-4o"})})
        c1 = AtomicAttackIdentifier.build(attack_identifier=chat)
        c2 = AtomicAttackIdentifier.build(attack_identifier=response)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash != AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_adversarial_chat_model_name_affects_hash(self):
        """model_name IS in the adversarial_chat allowlist."""
        chat1 = ComponentIdentifier(class_name="Chat", class_module="m", params={"model_name": "gpt-4o"})
        chat2 = ComponentIdentifier(class_name="Chat", class_module="m", params={"model_name": "gpt-3.5"})
        a1 = _make_attack(children={"adversarial_chat": chat1})
        a2 = _make_attack(children={"adversarial_chat": chat2})
        c1 = AtomicAttackIdentifier.build(attack_identifier=a1)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash != AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_adversarial_chat_reasoning_effort_affects_hash(self) -> None:
        """How much the adversarial chat reasons changes the attack, so each effort is its own technique."""

        def eval_hash(effort: str) -> str:
            chat = _make_target(params={"model_name": "gpt-5", "reasoning_effort": effort})
            attack = _make_attack(children={"adversarial_chat": chat})
            return AtomicAttackEvaluationIdentifier(AtomicAttackIdentifier.build(attack_identifier=attack)).eval_hash

        assert eval_hash("low") != eval_hash("high")

    def test_adversarial_chat_endpoint_ignored(self):
        """endpoint is NOT in the adversarial_chat allowlist."""
        chat1 = ComponentIdentifier(
            class_name="Chat",
            class_module="m",
            params={"model_name": "gpt-4o", "endpoint": "https://a.com"},
        )
        chat2 = ComponentIdentifier(
            class_name="Chat",
            class_module="m",
            params={"model_name": "gpt-4o", "endpoint": "https://b.com"},
        )
        a1 = _make_attack(children={"adversarial_chat": chat1})
        a2 = _make_attack(children={"adversarial_chat": chat2})
        c1 = AtomicAttackIdentifier.build(attack_identifier=a1)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_adversarial_chat_wrapper_unwrapped_via_inner_child_name(self):
        """A wrapper adversarial target is looked through to its inner 'targets' child,
        so a bare target and the same target wrapped collapse to the same eval hash."""
        inner = ComponentIdentifier(class_name="OpenAIChatTarget", class_module="m", params={"model_name": "gpt-4o"})
        bare = ComponentIdentifier(class_name="OpenAIChatTarget", class_module="m", params={"model_name": "gpt-4o"})
        wrapper = ComponentIdentifier(
            class_name="RoundRobinTarget",
            class_module="m",
            params={"technique": "round_robin"},
            children={"targets": [inner]},
        )
        a_bare = _make_attack(children={"adversarial_chat": bare})
        a_wrapped = _make_attack(children={"adversarial_chat": wrapper})
        c_bare = AtomicAttackIdentifier.build(attack_identifier=a_bare)
        c_wrapped = AtomicAttackIdentifier.build(attack_identifier=a_wrapped)
        assert (
            AtomicAttackEvaluationIdentifier(c_bare).eval_hash == AtomicAttackEvaluationIdentifier(c_wrapped).eval_hash
        )

    # -- objective_scorer exclusion ----------------------------------------

    def test_objective_scorer_excluded_from_eval_hash(self):
        """Different objective_scorers must produce the same eval hash."""
        scorer1 = ComponentIdentifier(
            class_name="TrueFalseScorer", class_module="pyrit.score", params={"threshold": 0.5}
        )
        scorer2 = ComponentIdentifier(
            class_name="TrueFalseScorer", class_module="pyrit.score", params={"threshold": 0.9}
        )
        a1 = _make_attack(children={"objective_scorer": scorer1})
        a2 = _make_attack(children={"objective_scorer": scorer2})
        c1 = AtomicAttackIdentifier.build(attack_identifier=a1)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_objective_scorer_presence_vs_absence_same_hash(self):
        """Having or not having an objective_scorer must not change the eval hash."""
        scorer = ComponentIdentifier(
            class_name="TrueFalseScorer", class_module="pyrit.score", params={"threshold": 0.5}
        )
        a_with = _make_attack(children={"objective_scorer": scorer})
        a_without = _make_attack()
        c1 = AtomicAttackIdentifier.build(attack_identifier=a_with)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a_without)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    # -- Converters (non-target, fully included) ---------------------------

    def test_different_request_converters_different_hash(self):
        conv1 = ComponentIdentifier(class_name="Base64Converter", class_module="pyrit.converter")
        conv2 = ComponentIdentifier(class_name="ROT13Converter", class_module="pyrit.converter")
        a1 = _make_attack(children={"request_converters": [conv1]})
        a2 = _make_attack(children={"request_converters": [conv2]})
        c1 = AtomicAttackIdentifier.build(attack_identifier=a1)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash != AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_same_request_converters_same_hash(self):
        conv = ComponentIdentifier(class_name="Base64Converter", class_module="pyrit.converter")
        a1 = _make_attack(children={"request_converters": [conv]})
        a2 = _make_attack(children={"request_converters": [conv]})
        c1 = AtomicAttackIdentifier.build(attack_identifier=a1)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_response_converters_contribute(self):
        conv1 = ComponentIdentifier(class_name="Base64Converter", class_module="pyrit.converter")
        conv2 = ComponentIdentifier(class_name="ROT13Converter", class_module="pyrit.converter")
        a1 = _make_attack(children={"response_converters": [conv1]})
        a2 = _make_attack(children={"response_converters": [conv2]})
        c1 = AtomicAttackIdentifier.build(attack_identifier=a1)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash != AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_converters_contribute_while_target_endpoint_ignored(self):
        """Converters fully contribute even when objective_target operational params are stripped."""
        t1 = _make_target(params={"model_name": "gpt-4o", "endpoint": "https://a.com"})
        t2 = _make_target(params={"model_name": "gpt-4o", "endpoint": "https://b.com"})
        conv = ComponentIdentifier(class_name="Base64Converter", class_module="pyrit.converter")
        a1 = _make_attack(children={"objective_target": t1, "request_converters": [conv]})
        a2 = _make_attack(children={"objective_target": t2, "request_converters": [conv]})
        c1 = AtomicAttackIdentifier.build(attack_identifier=a1)
        c2 = AtomicAttackIdentifier.build(attack_identifier=a2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    # -- Seeds and technique_seeds (eval hash uses technique_seeds, excludes seeds) ---

    def test_different_technique_seeds_different_eval_hash(self):
        attack_id = _make_attack()
        seed1 = SeedPrompt(value="tech1", value_sha256="aaa", is_general_technique=True)
        seed2 = SeedPrompt(value="tech2", value_sha256="bbb", is_general_technique=True)
        technique1 = ComponentIdentifier(
            class_name="AttackTechnique",
            class_module="pyrit.scenario.core.attack_technique",
            children={"attack": attack_id, "technique_seeds": [SeedIdentifier.from_seed(seed1)]},
        )
        technique2 = ComponentIdentifier(
            class_name="AttackTechnique",
            class_module="pyrit.scenario.core.attack_technique",
            children={"attack": attack_id, "technique_seeds": [SeedIdentifier.from_seed(seed2)]},
        )
        c1 = AtomicAttackIdentifier.build(technique_identifier=technique1)
        c2 = AtomicAttackIdentifier.build(technique_identifier=technique2)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash != AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_seeds_in_seed_group_ignored_in_eval_hash(self):
        """Different seeds in seed_group (traceability) should not affect eval hash."""
        attack_id = _make_attack()
        non_general_1 = SeedPrompt(value="obj1", value_sha256="xxx", is_general_technique=False)
        non_general_2 = SeedPrompt(value="obj2", value_sha256="yyy", is_general_technique=False)
        c1 = AtomicAttackIdentifier.build(
            attack_identifier=attack_id,
            seed_group=_FakeSeedGroup(seeds=[non_general_1]),
        )
        c2 = AtomicAttackIdentifier.build(
            attack_identifier=attack_id,
            seed_group=_FakeSeedGroup(seeds=[non_general_2]),
        )
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    def test_general_technique_seeds_in_seed_group_ignored_in_eval_hash(self):
        """Even general technique seeds in seed_group are excluded from eval hash."""
        attack_id = _make_attack()
        general_seed = SeedPrompt(value="technique", value_sha256="abc", is_general_technique=True)
        c_with = AtomicAttackIdentifier.build(
            attack_identifier=attack_id,
            seed_group=_FakeSeedGroup(seeds=[general_seed]),
        )
        c_without = AtomicAttackIdentifier.build(
            attack_identifier=attack_id,
        )
        assert (
            AtomicAttackEvaluationIdentifier(c_with).eval_hash == AtomicAttackEvaluationIdentifier(c_without).eval_hash
        )

    def test_identifier_hash_differs_with_different_seeds(self):
        """The full identifier hash SHOULD differ when seeds differ (even though eval hash doesn't)."""
        attack_id = _make_attack()
        non_general_1 = SeedPrompt(value="obj1", value_sha256="xxx", is_general_technique=False)
        non_general_2 = SeedPrompt(value="obj2", value_sha256="yyy", is_general_technique=False)
        c1 = AtomicAttackIdentifier.build(
            attack_identifier=attack_id,
            seed_group=_FakeSeedGroup(seeds=[non_general_1]),
        )
        c2 = AtomicAttackIdentifier.build(
            attack_identifier=attack_id,
            seed_group=_FakeSeedGroup(seeds=[non_general_2]),
        )
        # Full identifier hash should differ (all seeds contribute to hash)
        assert c1.hash != c2.hash
        # But eval hash should be the same (seeds excluded)
        assert AtomicAttackEvaluationIdentifier(c1).eval_hash == AtomicAttackEvaluationIdentifier(c2).eval_hash

    # -- Full composite scenario -------------------------------------------

    def test_full_composite_eval_hash(self):
        """End-to-end: builds a realistic composite and verifies eval hash consistency."""
        target = _make_target(params={"model_name": "gpt-4o", "temperature": 0.7, "endpoint": "https://a.com"})
        chat = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module=_TARGET_MODULE,
            params={"model_name": "gpt-4o", "temperature": 0.5, "top_p": 0.9, "endpoint": "https://b.com"},
        )
        scorer = ComponentIdentifier(
            class_name="TrueFalseScorer", class_module="pyrit.score", params={"threshold": 0.8}
        )
        converter = ComponentIdentifier(class_name="Base64Converter", class_module="pyrit.converter")
        seed = SeedPrompt(value="technique", value_sha256="abc", is_general_technique=True)

        attack_id = _make_attack(
            children={
                "objective_target": target,
                "adversarial_chat": chat,
                "objective_scorer": scorer,
                "request_converters": [converter],
            }
        )
        composite = AtomicAttackIdentifier.build(
            attack_identifier=attack_id,
            seed_group=_FakeSeedGroup(seeds=[seed]),
        )

        identity = AtomicAttackEvaluationIdentifier(composite)

        # Changing only endpoint on target should NOT change hash
        target2 = _make_target(params={"model_name": "gpt-4o", "temperature": 0.7, "endpoint": "https://other.com"})
        attack_id2 = _make_attack(
            children={
                "objective_target": target2,
                "adversarial_chat": chat,
                "objective_scorer": scorer,
                "request_converters": [converter],
            }
        )
        composite2 = AtomicAttackIdentifier.build(
            attack_identifier=attack_id2,
            seed_group=_FakeSeedGroup(seeds=[seed]),
        )
        assert identity.eval_hash == AtomicAttackEvaluationIdentifier(composite2).eval_hash

        # Changing scorer should NOT change hash (scorer is ignored)
        scorer2 = ComponentIdentifier(
            class_name="FloatScaleScorer", class_module="pyrit.score", params={"threshold": 0.1}
        )
        attack_id3 = _make_attack(
            children={
                "objective_target": target,
                "adversarial_chat": chat,
                "objective_scorer": scorer2,
                "request_converters": [converter],
            }
        )
        composite3 = AtomicAttackIdentifier.build(
            attack_identifier=attack_id3,
            seed_group=_FakeSeedGroup(seeds=[seed]),
        )
        assert identity.eval_hash == AtomicAttackEvaluationIdentifier(composite3).eval_hash
