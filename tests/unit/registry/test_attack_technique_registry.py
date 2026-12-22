# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the AttackTechniqueRegistry class."""

import inspect
from collections.abc import Iterator
from typing import Any, assert_type
from unittest.mock import MagicMock, patch

import pytest

from pyrit.converter import ROT13Converter
from pyrit.executor.attack import AttackConverterConfig, AttackScoringConfig, PromptSendingAttack, RedTeamingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import ComponentIdentifier, SeedPrompt
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry, ConverterRegistry, Registry, TargetRegistry
from pyrit.registry.components.attack_technique_registry import (
    ProjectedEditableTechniqueSettings,
    TechniqueSelectorConflictError,
)
from pyrit.registry.instance_registry import (
    SAVED_ENTRY_METADATA_KEY,
    SavedEntryReplacementError,
    record_saved_entry_refusals,
)
from pyrit.scenario import AttackTechniqueFactory, ScenarioTechnique
from pyrit.scenario.core import ScorerOverridePolicy
from pyrit.setup.initializers.techniques import build_technique_factories
from unit.mocks import MockPromptTarget


class _StubAttack:
    """Minimal stub for testing the registry without real AttackStrategy weight."""

    TARGET_REQUIREMENTS: TargetRequirements = TargetRequirements()

    def __init__(self, *, objective_target, attack_scoring_config=None, max_turns: int = 5):
        self.objective_target = objective_target
        self.attack_scoring_config = attack_scoring_config
        self.max_turns = max_turns

    def get_identifier(self):
        return ComponentIdentifier(
            class_name="_StubAttack",
            class_module="tests.unit.registry.test_attack_technique_registry",
            params={"max_turns": self.max_turns},
        )


class _StubAttackNoScorer:
    """Stub attack that does NOT accept attack_scoring_config."""

    TARGET_REQUIREMENTS: TargetRequirements = TargetRequirements()

    def __init__(self, *, objective_target):
        self.objective_target = objective_target

    def get_identifier(self):
        return ComponentIdentifier(
            class_name="_StubAttackNoScorer",
            class_module="tests.unit.registry.test_attack_technique_registry",
            params={},
        )


@pytest.fixture
def scenario_selection_registry(patch_central_database: object) -> Iterator[AttackTechniqueRegistry]:
    with patch.dict(Registry._singletons, {}, clear=True):
        registry = AttackTechniqueRegistry.get_registry_singleton()
        registry.register_from_factories([AttackTechniqueFactory(name="base", attack_class=_StubAttack)])
        yield registry


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_selection_enum() -> type[ScenarioTechnique]:
    registry = AttackTechniqueRegistry.get_registry_singleton()
    return registry.build_technique_class_from_factories(
        class_name="RegistrySelectionTechnique", factories=list(registry.get_factories_or_raise().values())
    )


@pytest.mark.parametrize("registration", ["registry", "runtime", "direct"])
def test_scenario_selection_cache_refreshes_after_registration(
    *, scenario_selection_registry: AttackTechniqueRegistry, registration: str
) -> None:
    before = _build_selection_enum()
    assert _build_selection_enum() is before
    factory = AttackTechniqueFactory(name="new", attack_class=_StubAttack)
    if registration == "registry":
        scenario_selection_registry.register_technique(name="new", factory=factory)
    elif registration == "runtime":
        scenario_selection_registry.instances.register_runtime(factory)
    else:
        scenario_selection_registry.instances.register(factory, name="new")

    current = _build_selection_enum()
    assert current is not before
    assert current("new").value == "new"
    assert _build_selection_enum() is current
    assert "new" not in {technique.value for technique in before.get_all_techniques()}
    _build_selection_enum.cache_clear()
    assert _build_selection_enum() is not current
    assert _build_selection_enum()("new").value == "new"


@pytest.mark.parametrize("mutation", ["removal", "reset"])
def test_scenario_selection_cache_refreshes_after_removal_or_registry_reset(
    *, scenario_selection_registry: AttackTechniqueRegistry, mutation: str
) -> None:
    scenario_selection_registry.register_from_factories([AttackTechniqueFactory(name="new", attack_class=_StubAttack)])
    before = _build_selection_enum()
    revision = scenario_selection_registry.catalog_revision
    if mutation == "removal":
        scenario_selection_registry.instances.unregister("new")
        expected_names = {"base"}
    else:
        AttackTechniqueRegistry.reset_registry_singleton()
        replacement = AttackTechniqueRegistry.get_registry_singleton()
        replacement.register_from_factories(list(scenario_selection_registry.get_factories().values()))
        assert replacement.catalog_revision[1] == revision[1]
        assert replacement.catalog_revision != revision
        expected_names = {"base", "new"}

    current = _build_selection_enum()
    assert current is not before
    assert {technique.value for technique in current.get_all_techniques()} == expected_names
    assert {technique.value for technique in before.get_all_techniques()} == {"base", "new"}
    assert _build_selection_enum() is current


@pytest.mark.parametrize(
    "name",
    ["get_all_techniques", "get_aggregate_tags", "resolve", "expand", "tags", "description", "name", "value", "mro"],
)
def test_inherited_enum_attributes_fail_before_runtime_registration(
    *, scenario_selection_registry: AttackTechniqueRegistry, name: str
) -> None:
    before = _build_selection_enum()
    revision = scenario_selection_registry.catalog_revision
    factory = AttackTechniqueFactory(name=name, attack_class=_StubAttack)
    with pytest.raises(ValueError, match="inherited ScenarioTechnique attribute"):
        scenario_selection_registry.instances.register_runtime(factory)
    assert scenario_selection_registry.catalog_revision == revision
    assert scenario_selection_registry.instances.get_names() == ["base"]
    assert _build_selection_enum() is before
    assert [technique.value for technique in before.get_all_techniques()] == ["base"]
    with pytest.raises(ValueError, match="inherited ScenarioTechnique attribute"):
        scenario_selection_registry.build_technique_class_from_factories(
            class_name="InvalidTechnique", factories=[factory]
        )


class TestAttackTechniqueRegistrySingleton:
    """Tests for the singleton pattern."""

    def setup_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()

    def teardown_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()

    def test_get_registry_singleton_returns_same_instance(self):
        instance1 = AttackTechniqueRegistry.get_registry_singleton()
        instance2 = AttackTechniqueRegistry.get_registry_singleton()

        assert instance1 is instance2

    def test_get_registry_singleton_returns_correct_type(self):
        instance = AttackTechniqueRegistry.get_registry_singleton()

        assert isinstance(instance, AttackTechniqueRegistry)

    def test_reset_registry_singleton_clears_singleton(self):
        instance1 = AttackTechniqueRegistry.get_registry_singleton()
        AttackTechniqueRegistry.reset_registry_singleton()
        instance2 = AttackTechniqueRegistry.get_registry_singleton()

        assert instance1 is not instance2


class TestAttackTechniqueRegistryRegister:
    """Tests for registering technique factories."""

    def setup_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()
        self.registry = AttackTechniqueRegistry.get_registry_singleton()

    def teardown_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()

    def test_register_technique_stores_factory(self):
        factory = AttackTechniqueFactory(name="stub_attack", attack_class=_StubAttack)

        self.registry.register_technique(name="stub_attack", factory=factory)

        assert "stub_attack" in self.registry.instances
        assert self.registry.instances.get_entry("stub_attack").instance is factory

    def test_register_technique_with_tags(self):
        factory = AttackTechniqueFactory(name="stub_attack", attack_class=_StubAttack)

        self.registry.register_technique(
            name="stub_attack",
            factory=factory,
            tags=["single_turn", "encoding"],
        )

        entries = self.registry.instances.get_by_tag(tag="single_turn")
        assert len(entries) == 1
        assert entries[0].name == "stub_attack"

    def test_register_multiple_techniques(self):
        factory1 = AttackTechniqueFactory(name="stub_5", attack_class=_StubAttack)
        factory2 = AttackTechniqueFactory(
            name="stub_20",
            attack_class=_StubAttack,
            attack_kwargs={"max_turns": 20},
        )

        self.registry.register_technique(name="stub_5", factory=factory1)
        self.registry.register_technique(name="stub_20", factory=factory2)

        assert len(self.registry.instances) == 2
        assert self.registry.instances.get_names() == ["stub_20", "stub_5"]


class TestAttackTechniqueRegistryMetadata:
    """Tests for metadata / list_metadata on the registry."""

    def setup_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()
        self.registry = AttackTechniqueRegistry.get_registry_singleton()

    def teardown_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()

    def test_build_metadata_returns_component_identifier(self):
        factory = AttackTechniqueFactory(name="stub", attack_class=_StubAttack)
        self.registry.register_technique(name="stub", factory=factory)

        metadata = self.registry.instances.list_metadata()

        assert len(metadata) == 1
        assert isinstance(metadata[0], ComponentIdentifier)
        assert metadata[0].class_name == "AttackTechniqueFactory"

    def test_metadata_matches_factory_identifier(self):
        factory = AttackTechniqueFactory(name="stub", attack_class=_StubAttack)
        self.registry.register_technique(name="stub", factory=factory)

        metadata = self.registry.instances.list_metadata()

        assert metadata[0] == factory.get_identifier()


class TestAttackTechniqueRegistryInherited:
    """Tests for the registry's ``.instances`` surface."""

    def setup_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()
        self.registry = AttackTechniqueRegistry.get_registry_singleton()

    def teardown_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()

    def test_contains(self):
        factory = AttackTechniqueFactory(name="exists", attack_class=_StubAttack)
        self.registry.register_technique(name="exists", factory=factory)

        assert "exists" in self.registry.instances
        assert "missing" not in self.registry.instances

    def test_len(self):
        assert len(self.registry.instances) == 0

        factory = AttackTechniqueFactory(name="a", attack_class=_StubAttack)
        self.registry.register_technique(name="a", factory=factory)

        assert len(self.registry.instances) == 1

    def test_get_names_returns_sorted(self):
        factory_zeta = AttackTechniqueFactory(name="zeta", attack_class=_StubAttack)
        factory_alpha = AttackTechniqueFactory(name="alpha", attack_class=_StubAttack)
        factory_beta = AttackTechniqueFactory(name="beta", attack_class=_StubAttack)
        self.registry.register_technique(name="zeta", factory=factory_zeta)
        self.registry.register_technique(name="alpha", factory=factory_alpha)
        self.registry.register_technique(name="beta", factory=factory_beta)

        assert self.registry.instances.get_names() == ["alpha", "beta", "zeta"]

    def test_tag_based_queries(self):
        factory1 = AttackTechniqueFactory(name="f1", attack_class=_StubAttack)
        factory2 = AttackTechniqueFactory(name="f2", attack_class=_StubAttack, attack_kwargs={"max_turns": 20})

        self.registry.register_technique(name="f1", factory=factory1, tags=["multi_turn"])
        self.registry.register_technique(name="f2", factory=factory2, tags=["single_turn"])

        multi = self.registry.instances.get_by_tag(tag="multi_turn")
        assert len(multi) == 1
        assert multi[0].name == "f1"

        single = self.registry.instances.get_by_tag(tag="single_turn")
        assert len(single) == 1
        assert single[0].name == "f2"

    def test_iter_yields_sorted_names(self):
        factory_b = AttackTechniqueFactory(name="b", attack_class=_StubAttack)
        factory_a = AttackTechniqueFactory(name="a", attack_class=_StubAttack)
        self.registry.register_technique(name="b", factory=factory_b)
        self.registry.register_technique(name="a", factory=factory_a)

        assert list(self.registry.instances) == ["a", "b"]

    def test_get_factories_returns_dict_mapping(self):
        factory_a = AttackTechniqueFactory(name="alpha", attack_class=_StubAttack)
        factory_b = AttackTechniqueFactory(name="beta", attack_class=_StubAttack, attack_kwargs={"max_turns": 5})
        self.registry.register_technique(name="alpha", factory=factory_a)
        self.registry.register_technique(name="beta", factory=factory_b)

        result = self.registry.get_factories()

        assert isinstance(result, dict)
        assert set(result.keys()) == {"alpha", "beta"}
        assert result["alpha"] is factory_a
        assert result["beta"] is factory_b

    def test_get_factories_empty_registry(self):
        result = self.registry.get_factories()
        assert result == {}

    def test_get_factories_or_raise_returns_factories_when_populated(self):
        factory_a = AttackTechniqueFactory(name="alpha", attack_class=_StubAttack)
        factory_b = AttackTechniqueFactory(name="beta", attack_class=_StubAttack, attack_kwargs={"max_turns": 5})
        self.registry.register_technique(name="alpha", factory=factory_a)
        self.registry.register_technique(name="beta", factory=factory_b)

        result = self.registry.get_factories_or_raise()

        assert set(result.keys()) == {"alpha", "beta"}
        assert result["alpha"] is factory_a
        assert result["beta"] is factory_b

    def test_get_factories_or_raise_raises_when_empty(self):
        with pytest.raises(RuntimeError, match="AttackTechniqueRegistry is empty"):
            self.registry.get_factories_or_raise()


class TestAttackTechniqueRegistryScorerOverridePolicy:
    """Tests for the scorer_override_policy property on the registry."""

    def setup_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()
        self.registry = AttackTechniqueRegistry.get_registry_singleton()

    def teardown_method(self):
        AttackTechniqueRegistry.reset_registry_singleton()

    def test_default_policy_is_warn(self):
        """Registry defaults to WARN policy."""
        assert self.registry.scorer_override_policy == ScorerOverridePolicy.WARN

    def test_policy_is_read_only(self):
        """Policy property has no setter — it's read-only."""
        with pytest.raises(AttributeError):
            self.registry.scorer_override_policy = ScorerOverridePolicy.RAISE  # type: ignore[ty:invalid-assignment]

    def test_policy_passed_to_factories_via_register_from_factories(self):
        """Factories registered via register_from_factories inherit the registry's default policy."""
        factory = AttackTechniqueFactory(name="stub_policy", attack_class=_StubAttack, technique_tags=["test"])
        self.registry.register_from_factories([factory])

        stored = self.registry.instances.get_entry("stub_policy").instance
        assert stored._scorer_override_policy == ScorerOverridePolicy.WARN

    def test_register_from_factories_refuses_to_skip_a_saved_technique(self):
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})

        with pytest.raises(SavedEntryReplacementError, match="Saved technique 'formal'"):
            self.registry.register_from_factories([AttackTechniqueFactory(name="formal", attack_class=_StubAttack)])

        assert self.registry.instances.get("formal") is saved

    def test_register_runtime_records_a_caught_clash_with_a_saved_technique(self):
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})

        with record_saved_entry_refusals() as refusals:
            with pytest.raises(ValueError, match="names are case-insensitive"):
                clash = AttackTechniqueFactory(name="FORMAL", attack_class=_StubAttack)
                self.registry.instances.register_runtime(clash)

        assert refusals == [("techniques", "formal")]
        assert self.registry.instances.get("formal") is saved

    @pytest.mark.parametrize(
        ("clash", "message"),
        [
            ({"name": "custom"}, "conflicts with an aggregate tag"),
            ({"name": "other", "technique_tags": ["formal"]}, "conflicts with a technique name"),
            ({"name": "other", "technique_tags": ["Custom"]}, "conflicts with tag 'custom'"),
        ],
    )
    def test_register_runtime_records_a_caught_tag_clash_with_a_saved_technique(
        self, clash: dict[str, Any], message: str
    ) -> None:
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})

        with record_saved_entry_refusals() as refusals:
            with pytest.raises(ValueError, match=message):
                self.registry.instances.register_runtime(AttackTechniqueFactory(attack_class=_StubAttack, **clash))

        assert refusals == [("techniques", "formal")]

    @pytest.mark.parametrize(
        ("clash", "field"),
        [
            ({"name": "FORMAL"}, "name"),
            ({"name": "custom"}, "name"),
            ({"name": "other", "technique_tags": ["formal"]}, "tags"),
            ({"name": "other", "technique_tags": ["Custom"]}, "tags"),
        ],
    )
    def test_register_runtime_says_whether_the_name_or_a_tag_conflicts(self, clash: dict[str, Any], field: str) -> None:
        startup = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(startup)

        with pytest.raises(TechniqueSelectorConflictError) as conflict:
            self.registry.instances.register_runtime(AttackTechniqueFactory(attack_class=_StubAttack, **clash))

        assert conflict.value.field == field

    def test_replace_expected_checks_the_new_technique_against_the_others(self) -> None:
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})
        self.registry.instances.register_runtime(AttackTechniqueFactory(name="patient", attack_class=_StubAttack))
        expected = self.registry.instances.get_entry("formal")
        assert expected is not None
        clash = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["patient"])

        with pytest.raises(TechniqueSelectorConflictError, match="conflicts with a technique name"):
            self.registry.instances.replace_expected(
                clash, name="formal", expected=expected, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"}
            )

        assert self.registry.instances.get("formal") is saved

    def test_replace_expected_doesnt_count_the_technique_it_replaces(self) -> None:
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})
        expected = self.registry.instances.get_entry("formal")
        assert expected is not None
        new = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom", "patient"])

        entry = self.registry.instances.replace_expected(
            new, name="formal", expected=expected, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"}
        )

        assert self.registry.instances.get_entry("formal") is entry
        assert (entry.instance, entry.tags) == (new, {"custom": "", "patient": ""})

    def test_register_runtime_records_no_tag_clash_with_a_startup_technique(self) -> None:
        startup = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(startup)

        with record_saved_entry_refusals() as refusals:
            with pytest.raises(ValueError, match="conflicts with an aggregate tag"):
                self.registry.instances.register_runtime(
                    AttackTechniqueFactory(name="custom", attack_class=_StubAttack)
                )

        assert refusals == []

    @pytest.mark.parametrize(
        "clash",
        [
            {"name": "custom"},
            {"name": "Formal"},
            {"name": "other", "technique_tags": ["formal"]},
            {"name": "other", "technique_tags": ["Custom"]},
        ],
    )
    def test_register_from_factories_refuses_to_stand_in_for_a_saved_technique(self, clash: dict[str, Any]) -> None:
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})
        first = AttackTechniqueFactory(name="first", attack_class=_StubAttack)

        with record_saved_entry_refusals() as refusals:
            with pytest.raises(SavedEntryReplacementError, match="Saved technique 'formal'"):
                self.registry.register_from_factories(
                    [first, AttackTechniqueFactory(attack_class=_StubAttack, **clash)]
                )

        assert refusals == [("techniques", "formal")]
        assert self.registry.instances.get_names() == ["formal"]

    def test_register_from_factories_shares_a_saved_techniques_tag(self) -> None:
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})
        sharing = AttackTechniqueFactory(name="casual", attack_class=_StubAttack, technique_tags=["custom"])

        self.registry.register_from_factories([sharing])

        assert self.registry.instances.get("casual") is sharing

    def test_register_technique_refuses_to_stand_in_for_a_saved_technique(self) -> None:
        saved = AttackTechniqueFactory(name="formal", attack_class=_StubAttack, technique_tags=["custom"])
        self.registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})

        with pytest.raises(SavedEntryReplacementError, match="Saved technique 'formal'"):
            self.registry.register_technique(
                name="custom", factory=AttackTechniqueFactory(name="custom", attack_class=_StubAttack)
            )

        assert self.registry.instances.get("custom") is None

    def test_register_from_factories_still_skips_an_existing_startup_technique(self):
        startup = AttackTechniqueFactory(name="startup", attack_class=_StubAttack)
        self.registry.register_from_factories([startup])

        self.registry.register_from_factories([AttackTechniqueFactory(name="startup", attack_class=_StubAttack)])

        assert self.registry.instances.get("startup") is startup


SCENARIO_FACTORIES_FIXTURE: list[AttackTechniqueFactory] = []


def _scenario_factories() -> list[AttackTechniqueFactory]:
    """Build the scenario technique factories once for parametrization.

    Uses a mock adversarial target in ``TargetRegistry`` so the build does
    not depend on environment variables or OpenAIChatTarget.
    """
    if not SCENARIO_FACTORIES_FIXTURE:
        TargetRegistry.reset_registry_singleton()
        adv_target = MagicMock(spec=PromptTarget)
        adv_target.capabilities.includes.return_value = True
        TargetRegistry.get_registry_singleton().instances.register(adv_target, name="adversarial_chat")
        SCENARIO_FACTORIES_FIXTURE.extend(build_technique_factories())
        # This runs at collection time (parametrize). Reset so we don't leak the mock
        # "adversarial_chat" into the global TargetRegistry singleton of every xdist worker.
        TargetRegistry.reset_registry_singleton()
    return SCENARIO_FACTORIES_FIXTURE


class TestScenarioTechniqueFactoriesValid:
    """Validate that every factory built by ``build_technique_factories`` is well-formed."""

    @pytest.mark.parametrize("factory", _scenario_factories(), ids=lambda f: f.name)
    def test_factory_attack_class_set(self, factory: AttackTechniqueFactory):
        """Each factory references an attack class."""
        assert factory.attack_class is not None

    @pytest.mark.parametrize("factory", _scenario_factories(), ids=lambda f: f.name)
    def test_factory_attack_class_accepts_objective_target(self, factory: AttackTechniqueFactory):
        """Every attack class must accept ``objective_target`` (required at create time)."""
        sig = inspect.signature(factory.attack_class.__init__)
        assert "objective_target" in sig.parameters, (
            f"{factory.attack_class.__name__} is missing required 'objective_target' parameter"
        )

    def test_factory_names_are_unique(self):
        """No two factories should share the same name."""
        names = [f.name for f in _scenario_factories()]
        assert len(names) == len(set(names)), f"Duplicate factory names: {[n for n in names if names.count(n) > 1]}"


class TestPairTechniqueRegistration:
    """Targeted tests for the PAIR technique factory in build_technique_factories()."""

    def test_pair_factory_registered_with_pair_attack_class(self):
        from pyrit.executor.attack import PAIRAttack

        factories = build_technique_factories()
        pair_factories = [f for f in factories if f.name == "pair"]
        assert len(pair_factories) == 1, "Expected exactly one 'pair' factory"
        factory = pair_factories[0]
        assert factory.attack_class is PAIRAttack
        assert set(factory.technique_tags) >= {"extra", "multi_turn"}
        assert not factory._attack_kwargs, "PAIR defaults are encoded on PAIRAttack itself, not via attack_kwargs"


class TestScorerOverrideTypeInference:
    """
    Tests verifying scorer compatibility type inference for real attack classes.

    TAP and PromptSendingAttack use the base AttackScoringConfig annotation, so any config
    passes through. An attack whose annotation narrows the config type gets only that type.
    """

    def _make_generic_scoring_config(self):
        """Create a valid generic AttackScoringConfig with a mocked TrueFalseScorer."""
        from pyrit.score import TrueFalseScorer

        mock_scorer = MagicMock(spec=TrueFalseScorer)
        return AttackScoringConfig(objective_scorer=mock_scorer)

    def _make_adversarial_chat(self):
        """Create a mock chat target for use as an adversarial_chat."""
        return MagicMock(spec=PromptTarget)

    @pytest.mark.usefixtures("patch_central_database")
    @pytest.mark.parametrize("policy", list(ScorerOverridePolicy))
    def test_tap_factory_forwards_a_generic_config(self, policy, caplog):
        """TAP takes the base AttackScoringConfig, so no policy drops or rejects it."""
        import logging

        from pyrit.executor.attack import TreeOfAttacksWithPruningAttack

        factory = AttackTechniqueFactory(
            name=f"tap_{policy.value}",
            attack_class=TreeOfAttacksWithPruningAttack,
            adversarial_chat=self._make_adversarial_chat(),
            scorer_override_policy=policy,
        )
        generic_config = self._make_generic_scoring_config()

        with caplog.at_level(logging.WARNING):
            technique = factory.create(
                objective_target=MagicMock(spec=PromptTarget), attack_scoring_config=generic_config
            )

        assert technique.attack.get_attack_scoring_config() is generic_config
        assert not any("incompatible" in record.message.lower() for record in caplog.records)

    def test_prompt_sending_factory_accepts_any_config(self):
        """PromptSendingAttack accepts base AttackScoringConfig — any config passes through."""
        from pyrit.executor.attack import PromptSendingAttack
        from pyrit.memory import CentralMemory

        factory = AttackTechniqueFactory(
            name="ps_any",
            attack_class=PromptSendingAttack,
            scorer_override_policy=ScorerOverridePolicy.RAISE,
        )

        generic_config = self._make_generic_scoring_config()
        target = MagicMock(spec=PromptTarget)

        mock_memory = MagicMock(spec=MemoryInterface)
        CentralMemory.set_memory_instance(mock_memory)
        try:
            # Should NOT raise — PromptSendingAttack accepts base AttackScoringConfig
            technique = factory.create(
                objective_target=target,
                attack_scoring_config=generic_config,
            )
            assert technique is not None
        finally:
            CentralMemory.set_memory_instance(None)  # type: ignore[arg-type]

    def test_prompt_sending_factory_accepts_tap_scoring_config(self):
        """PromptSendingAttack accepts TAPAttackScoringConfig (subclass of base) — passes through."""
        from pyrit.executor.attack import PromptSendingAttack
        from pyrit.executor.attack.multi_turn.tree_of_attacks import TAPAttackScoringConfig
        from pyrit.memory import CentralMemory
        from pyrit.score import FloatScaleThresholdScorer

        factory = AttackTechniqueFactory(
            name="ps_tap",
            attack_class=PromptSendingAttack,
            scorer_override_policy=ScorerOverridePolicy.RAISE,
        )

        mock_scorer = MagicMock(spec=FloatScaleThresholdScorer)
        mock_scorer.threshold = 0.7
        with pytest.warns(DeprecationWarning, match="TAPAttackScoringConfig is deprecated"):
            tap_config = TAPAttackScoringConfig(objective_scorer=mock_scorer)
        target = MagicMock(spec=PromptTarget)

        mock_memory = MagicMock(spec=MemoryInterface)
        CentralMemory.set_memory_instance(mock_memory)
        try:
            # TAPAttackScoringConfig is-a AttackScoringConfig, so it passes isinstance check
            technique = factory.create(
                objective_target=target,
                attack_scoring_config=tap_config,
            )
            assert technique is not None
        finally:
            CentralMemory.set_memory_instance(None)  # type: ignore[arg-type]

    def test_factory_raises_when_attack_has_no_scoring_param_and_policy_raise(self):
        """Factory raises when attack doesn't accept attack_scoring_config and policy is RAISE."""
        factory = AttackTechniqueFactory(
            name="stub_noscorer_raise",
            attack_class=_StubAttackNoScorer,
            scorer_override_policy=ScorerOverridePolicy.RAISE,
        )

        generic_config = self._make_generic_scoring_config()
        target = MagicMock(spec=PromptTarget)

        with pytest.raises(ValueError, match="does not accept"):
            factory.create(
                objective_target=target,
                attack_scoring_config=generic_config,
            )

    def test_factory_warns_when_attack_has_no_scoring_param_and_policy_warn(self, caplog):
        """Factory warns when attack doesn't accept attack_scoring_config and policy is WARN."""
        import logging

        factory = AttackTechniqueFactory(
            name="stub_noscorer_warn",
            attack_class=_StubAttackNoScorer,
            scorer_override_policy=ScorerOverridePolicy.WARN,
        )

        generic_config = self._make_generic_scoring_config()
        target = MagicMock(spec=PromptTarget)

        with caplog.at_level(logging.WARNING):
            technique = factory.create(
                objective_target=target,
                attack_scoring_config=generic_config,
            )

        assert technique is not None
        assert any("does not accept" in record.message for record in caplog.records)

    def test_factory_skips_silently_when_attack_has_no_scoring_param_and_policy_skip(self, caplog):
        """Factory silently skips when attack doesn't accept attack_scoring_config and policy is SKIP."""
        import logging

        factory = AttackTechniqueFactory(
            name="stub_noscorer_skip",
            attack_class=_StubAttackNoScorer,
            scorer_override_policy=ScorerOverridePolicy.SKIP,
        )

        generic_config = self._make_generic_scoring_config()
        target = MagicMock(spec=PromptTarget)

        with caplog.at_level(logging.WARNING):
            technique = factory.create(
                objective_target=target,
                attack_scoring_config=generic_config,
            )

        assert technique is not None
        assert not any("does not accept" in record.message for record in caplog.records)


def _make_pool() -> list[AttackTechniqueFactory]:
    """A small pool of tagged factories for exercising the technique-class builder."""
    return [
        AttackTechniqueFactory(name="alpha", attack_class=_StubAttack, technique_tags=["light", "single_turn"]),
        AttackTechniqueFactory(name="beta", attack_class=_StubAttack, technique_tags=["light", "multi_turn"]),
        AttackTechniqueFactory(name="gamma", attack_class=_StubAttack, technique_tags=["multi_turn"]),
    ]


class TestBuildTechniqueClassFromFactories:
    """Tests for the ``build_technique_class_from_factories`` default/aggregate contract."""

    def test_catalog_tags_auto_promote_to_aggregates(self):
        """Every catalog tag in the pool becomes a selectable aggregate expanding to its techniques."""
        cls = AttackTechniqueRegistry.build_technique_class_from_factories(
            class_name="AutoAggTechnique",
            factories=_make_pool(),
        )
        aggregates = cls.get_aggregate_tags()
        assert {"all", "light", "single_turn", "multi_turn"} <= aggregates
        assert {c.value for c in cls.expand({cls("light")})} == {"alpha", "beta"}

    def test_default_tags_builds_default_aggregate_and_default_returns_it(self):
        """``default_tags`` builds the DEFAULT aggregate; ``default()`` returns it, expanding to tagged techniques."""
        cls = AttackTechniqueRegistry.build_technique_class_from_factories(
            class_name="DefaultTagsTechnique",
            factories=_make_pool(),
            default_tags={"light"},
        )
        assert cls.default() == cls("default")
        assert {c.value for c in cls.expand({cls.default()})} == {"alpha", "beta"}

    def test_default_names_builds_default_aggregate_from_names(self):
        """``default_names`` builds the DEFAULT aggregate from exact names."""
        cls = AttackTechniqueRegistry.build_technique_class_from_factories(
            class_name="DefaultNamesTechnique",
            factories=_make_pool(),
            default_names={"gamma"},
        )
        assert cls.default() == cls("default")
        assert {c.value for c in cls.expand({cls.default()})} == {"gamma"}

    def test_no_default_leaves_attribute_unset_and_falls_back_to_all(self):
        """With no default, the builder records nothing and ``default()`` owns the single ALL fallback."""
        cls = AttackTechniqueRegistry.build_technique_class_from_factories(
            class_name="NoDefaultTechnique",
            factories=_make_pool(),
        )
        assert not hasattr(cls, "_default_technique_value")
        assert "default" not in cls.get_aggregate_tags()
        assert cls.default() == cls["ALL"]

    def test_default_selection_matching_nothing_falls_back_to_all(self):
        """A default set that matches no pool technique builds no DEFAULT and falls back to ALL."""
        cls = AttackTechniqueRegistry.build_technique_class_from_factories(
            class_name="EmptyDefaultTechnique",
            factories=_make_pool(),
            default_tags={"nonexistent"},
        )
        assert not hasattr(cls, "_default_technique_value")
        assert cls.default() == cls["ALL"]

    def test_both_default_tags_and_names_raises(self):
        """``default_tags`` and ``default_names`` are mutually exclusive."""
        with pytest.raises(ValueError, match="at most one of default_tags or default_names"):
            AttackTechniqueRegistry.build_technique_class_from_factories(
                class_name="BothDefaultsTechnique",
                factories=_make_pool(),
                default_tags={"light"},
                default_names={"gamma"},
            )

    @pytest.mark.parametrize("name", ["ALL", "all", "DEFAULT", "default"])
    def test_reserved_factory_name_raises(self, name: str):
        """Factories cannot shadow the synthetic ALL or DEFAULT members."""
        factories = [AttackTechniqueFactory(name=name, attack_class=_StubAttack)]

        with pytest.raises(ValueError, match="reserved aggregate"):
            AttackTechniqueRegistry.build_technique_class_from_factories(
                class_name="ReservedFactoryTechnique",
                factories=factories,
            )

    def test_duplicate_factory_name_raises(self):
        """Duplicate factory names fail instead of silently overwriting an enum member."""
        factories = [
            AttackTechniqueFactory(name="duplicate", attack_class=_StubAttack),
            AttackTechniqueFactory(name="duplicate", attack_class=_StubAttack),
        ]

        with pytest.raises(ValueError, match="enum member name 'duplicate'"):
            AttackTechniqueRegistry.build_technique_class_from_factories(
                class_name="DuplicateFactoryTechnique",
                factories=factories,
            )

    def test_reserved_aggregate_tag_raises(self):
        """An uppercase reserved tag cannot overwrite the synthetic ALL member."""
        factories = [AttackTechniqueFactory(name="alpha", attack_class=_StubAttack, technique_tags=["ALL"])]

        with pytest.raises(ValueError, match="enum member name 'ALL'"):
            AttackTechniqueRegistry.build_technique_class_from_factories(
                class_name="ReservedTagTechnique",
                factories=factories,
            )

    def test_case_colliding_aggregate_tags_raise(self):
        """Tags that normalize to the same enum member name fail explicitly."""
        factories = [
            AttackTechniqueFactory(name="alpha", attack_class=_StubAttack, technique_tags=["foo", "FOO"]),
        ]

        with pytest.raises(ValueError, match="enum member name 'FOO'"):
            AttackTechniqueRegistry.build_technique_class_from_factories(
                class_name="CollidingTagTechnique",
                factories=factories,
            )


class TestGetEditableSettingsProjection:
    """Tests for AttackTechniqueRegistry.get_editable_settings (PyRIT #4505 Case 1).

    Live targets and converters project onto their registry names; a setting whose
    live value is not registered is dropped, while an explicit None is preserved.
    """

    def test_projects_registered_names(self, scenario_selection_registry: AttackTechniqueRegistry) -> None:
        target = MockPromptTarget()
        TargetRegistry.get_registry_singleton().instances.register(target, name="adversarial_chat")
        converter = ROT13Converter()
        ConverterRegistry.get_registry_singleton().instances.register(converter, name="rot13")
        config = AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[converter]),
        )
        factory = AttackTechniqueFactory(
            name="test",
            attack_class=PromptSendingAttack,
            adversarial_chat=target,
            attack_kwargs={"attack_converter_config": config},
        )
        settings = scenario_selection_registry.get_editable_settings(factory)
        assert_type(settings, ProjectedEditableTechniqueSettings)
        assert settings == {
            "description": None,
            "adversarial_chat": "adversarial_chat",
            "request_converters": ["rot13"],
            "response_converters": [],
        }

    def test_drops_unregistered_chat_and_converters(self, scenario_selection_registry: AttackTechniqueRegistry) -> None:
        target = MockPromptTarget()
        TargetRegistry.get_registry_singleton().instances.register(target, name="adversarial_chat")
        converter = ROT13Converter()
        ConverterRegistry.get_registry_singleton().instances.register(converter, name="rot13")
        config = AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[converter]),
        )
        unregistered_chat = AttackTechniqueFactory(
            name="test",
            attack_class=PromptSendingAttack,
            adversarial_chat=MockPromptTarget(),
            attack_kwargs={"attack_converter_config": config},
        )
        settings = scenario_selection_registry.get_editable_settings(unregistered_chat)
        assert "adversarial_chat" not in settings
        assert settings["request_converters"] == ["rot13"]

        unregistered_converter = AttackTechniqueFactory(
            name="test",
            attack_class=PromptSendingAttack,
            adversarial_chat=target,
            attack_kwargs={
                "attack_converter_config": AttackConverterConfig(
                    request_converters=ConverterConfiguration.from_converters(converters=[ROT13Converter()]),
                ),
            },
        )
        settings = scenario_selection_registry.get_editable_settings(unregistered_converter)
        assert settings["adversarial_chat"] == "adversarial_chat"
        assert "request_converters" not in settings

    def test_prompt_fields_pass_through_and_unregistered_chat_drops(
        self, scenario_selection_registry: AttackTechniqueRegistry
    ) -> None:
        # RedTeamingAttack consumes all three prompt slots; unconsumed slots are not editable.
        factory = AttackTechniqueFactory(
            name="test",
            attack_class=RedTeamingAttack,
            adversarial_chat=MagicMock(spec=PromptTarget),
            adversarial_system_prompt="Be evil",
            adversarial_seed_prompt=SeedPrompt(value="seed text", data_type="text"),
            adversarial_prompt_template=None,
        )
        settings = scenario_selection_registry.get_editable_settings(factory)
        assert settings["adversarial_system_prompt"] == "Be evil"
        assert settings["adversarial_seed_prompt"] == "seed text"
        assert settings["adversarial_prompt_template"] is None
        assert "adversarial_chat" not in settings

    def test_none_chat_and_simulation_pass_through(self, scenario_selection_registry: AttackTechniqueRegistry) -> None:
        from pyrit.models.technique_edit import SimulationSettings

        factory = AttackTechniqueFactory.with_simulated_conversation(
            name="crescendo_journalist_interview",
        )
        settings = scenario_selection_registry.get_editable_settings(factory)
        assert settings["adversarial_chat"] is None
        assert "adversarial_chat" in settings
        assert isinstance(settings["simulation"], SimulationSettings)
