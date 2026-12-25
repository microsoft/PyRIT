# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``MatrixAtomicAttackBuilder`` and its module-level helpers.

The builder centralizes the technique × dataset (× optional adversarial target)
cross-product for scenarios whose attacks form such a grid. These tests pin the contract:

* cross-product cardinality across techniques, datasets, and the optional
  adversarial-target axis,
* default and custom ``atomic_attack_name`` / ``display_group`` derivation,
* ``factory.create`` adversarial-chat forwarding (and the ``AtomicAttack``
  ``adversarial_chat`` it stamps),
* seed-technique compatibility filtering (skip vs. subset), and
* optional baseline emission from the flattened seed groups.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from pyrit.executor.attack import AttackStrategy, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    ScorerCapabilityName,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import CapabilityName, PromptTarget, TargetRequirements
from pyrit.scenario import (
    AttackTechnique,
    AttackTechniqueFactory,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    TechniqueRequirements,
)
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    MatrixCombo,
    build_baseline_atomic_attack,
    build_baseline_atomic_attacks,
    build_matrix_atomic_attacks,
    filter_compatible_seed_groups,
    split_seed_groups,
)
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import ScorerRequirements, SubStringScorer, TrueFalseScorer
from tests.unit.mocks import MockPromptTarget, accept_scenario_scoring


def _mock_factory(*, name: str, seed_technique=None, adversarial_chat=None) -> MagicMock:
    """Build a controllable ``AttackTechniqueFactory`` stand-in.

    ``create`` returns a fresh sentinel ``AttackTechnique`` so callers can assert
    on the (objective_target, scoring_config, adversarial_chat) kwargs it received.
    """
    factory = MagicMock(spec=AttackTechniqueFactory)
    factory.name = name
    factory.seed_technique = seed_technique
    factory.adversarial_chat = adversarial_chat
    factory.attack_class = PromptSendingAttack
    factory.requirements = TechniqueRequirements()
    # Mirror the real factory: with no simulated-conversation seed, resolution returns
    # whatever adversarial_chat was baked (possibly None). Tests that exercise the
    # simulated-conversation lazy path override this return value explicitly.
    factory.resolve_adversarial_chat.return_value = adversarial_chat
    factory.create.return_value = AttackTechnique(attack=MagicMock(spec=AttackStrategy), seed_technique=seed_technique)
    return accept_scenario_scoring(factory)


def _seed_group(*, objective: str) -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value=objective)])


def _builder(*, baseline_requirements: SeedGroupRequirements | None = None) -> MatrixAtomicAttackBuilder:
    return MatrixAtomicAttackBuilder(
        objective_target=MagicMock(spec=PromptTarget),
        objective_scorer=MagicMock(spec=TrueFalseScorer),
        scorer_requirements=ScorerRequirements(),
        baseline_requirements=baseline_requirements or SeedGroupRequirements(),
        memory_labels={"op": "unit"},
    )


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixCompatibilityPolicy:
    @pytest.mark.parametrize("policy", list(IncompatibleTechniquePolicy))
    @pytest.mark.parametrize("mismatch", ["target", "dataset"])
    def test_known_mismatch_follows_policy(
        self, *, policy: IncompatibleTechniquePolicy, mismatch: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context")])
        requirements = (
            TechniqueRequirements(
                objective_target=TargetRequirements(native_required=frozenset({CapabilityName.JSON_OUTPUT}))
            )
            if mismatch == "target"
            else TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True))
        )
        factory = AttackTechniqueFactory(name="strict", attack_class=PromptSendingAttack, requirements=requirements)
        builder = MatrixAtomicAttackBuilder(
            objective_target=MockPromptTarget(),
            objective_scorer=SubStringScorer(substring="default"),
            scorer_requirements=ScorerRequirements(),
            baseline_requirements=SeedGroupRequirements(),
            incompatible_technique_policy=policy,
        )
        with patch.object(factory, "create", wraps=factory.create) as create:
            if policy is IncompatibleTechniquePolicy.RAISE:
                with pytest.raises(IncompatibleTechniqueError, match="strict"):
                    builder.build(technique_factories={"strict": factory}, dataset_groups={"dataset": [source]})
            else:
                atomics = builder.build(
                    technique_factories={"strict": factory},
                    dataset_groups={"dataset": [source]},
                    include_baseline=True,
                )
                assert len(atomics) == 1
                assert atomics[0].seed_groups[0] is source
                assert "strict" in caplog.text
            create.assert_not_called()

    @pytest.mark.parametrize("error_type", [TypeError, ValueError])
    def test_unrelated_factory_error_propagates(self, *, error_type: type[Exception]) -> None:
        factory = AttackTechniqueFactory(name="broken", attack_class=PromptSendingAttack)
        builder = MatrixAtomicAttackBuilder(
            objective_target=MockPromptTarget(),
            objective_scorer=SubStringScorer(substring="default"),
            scorer_requirements=ScorerRequirements(),
            baseline_requirements=SeedGroupRequirements(),
        )
        with patch.object(factory, "create", side_effect=error_type("unexpected construction error")):
            with pytest.raises(error_type, match="unexpected construction error"):
                builder.build(
                    technique_factories={"broken": factory},
                    dataset_groups={"dataset": [_seed_group(objective="objective")]},
                )

    def test_adaptation_summary_is_not_repeated_for_target_axis(self, caplog: pytest.LogCaptureFixture) -> None:
        source = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context")])
        factory = AttackTechniqueFactory(
            name="adapted",
            attack_class=PromptSendingAttack,
            requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
        )
        builder = MatrixAtomicAttackBuilder(
            objective_target=MockPromptTarget(),
            objective_scorer=SubStringScorer(substring="default"),
            scorer_requirements=ScorerRequirements(),
            baseline_requirements=SeedGroupRequirements(),
        )

        atomics = builder.build(
            technique_factories={"adapted": factory},
            dataset_groups={"dataset": [source]},
            adversarial_targets=[("first", MockPromptTarget()), ("second", MockPromptTarget())],
        )

        assert len(atomics) == 2
        assert all(atomic.seed_groups[0] is source for atomic in atomics)
        summaries = [record for record in caplog.records if record.name.endswith("technique_requirements")]
        assert len(summaries) == 1
        assert "1 require objective-only adaptation" in summaries[0].getMessage()


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixComboNaming:
    """Default ``atomic_attack_name`` / ``display_group`` helpers via ``MatrixCombo``."""

    def test_default_name_without_target(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
        )
        assert [a.atomic_attack_name for a in result] == ["tech_ds"]

    def test_default_name_with_target_axis(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            adversarial_targets=[("advA", MagicMock(spec=PromptTarget))],
        )
        assert [a.atomic_attack_name for a in result] == ["tech__advA_ds"]

    def test_default_display_group_is_technique(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
        )
        assert result[0].display_group == "tech"


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixBuildCrossProduct:
    """Cardinality and ordering of the produced cross-product."""

    def test_two_techniques_one_dataset_no_targets(self):
        builder = _builder()
        result = builder.build(
            technique_factories={
                "alpha": _mock_factory(name="alpha"),
                "beta": _mock_factory(name="beta"),
            },
            dataset_groups={"ds": [_seed_group(objective="o1")]},
        )
        assert [a.atomic_attack_name for a in result] == ["alpha_ds", "beta_ds"]

    def test_one_technique_two_targets_one_dataset(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            adversarial_targets=[
                ("advA", MagicMock(spec=PromptTarget)),
                ("advB", MagicMock(spec=PromptTarget)),
            ],
        )
        assert [a.atomic_attack_name for a in result] == ["tech__advA_ds", "tech__advB_ds"]

    def test_one_technique_one_target_two_datasets(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={
                "ds1": [_seed_group(objective="o1")],
                "ds2": [_seed_group(objective="o2")],
            },
            adversarial_targets=[("advA", MagicMock(spec=PromptTarget))],
        )
        assert [a.atomic_attack_name for a in result] == ["tech__advA_ds1", "tech__advA_ds2"]


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixAdversarialForwarding:
    """The adversarial-target axis must drive both ``factory.create`` and ``AtomicAttack``."""

    def test_create_called_with_adversarial_chat_per_target(self):
        builder = _builder()
        factory = _mock_factory(name="tech")
        target_a = MagicMock(spec=PromptTarget)
        target_b = MagicMock(spec=PromptTarget)
        builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            adversarial_targets=[("advA", target_a), ("advB", target_b)],
        )
        assert factory.create.call_count == 2
        injected = {call.kwargs["adversarial_chat"] for call in factory.create.call_args_list}
        assert injected == {target_a, target_b}

    def test_atomic_attack_adversarial_chat_is_resolved_target(self):
        builder = _builder()
        target_a = MagicMock(spec=PromptTarget)
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            adversarial_targets=[("advA", target_a)],
        )
        assert result[0]._adversarial_chat is target_a

    def test_no_target_axis_uses_factory_adversarial_chat(self):
        builder = _builder()
        baked = MagicMock(spec=PromptTarget)
        factory = _mock_factory(name="tech", adversarial_chat=baked)
        result = builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
        )
        assert factory.create.call_args.kwargs["adversarial_chat"] is None
        assert result[0]._adversarial_chat is baked

    def test_no_target_axis_stamps_factory_resolved_adversarial_chat(self):
        # A simulated-conversation technique with no baked adversarial_chat resolves the
        # default lazily via factory.resolve_adversarial_chat(); the builder must stamp that
        # onto the AtomicAttack so seed-group expansion has an adversarial chat to use.
        builder = _builder()
        resolved = MagicMock(spec=PromptTarget)
        factory = _mock_factory(name="tech")
        factory.resolve_adversarial_chat.return_value = resolved
        result = builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
        )
        assert factory.create.call_args.kwargs["adversarial_chat"] is None
        assert result[0]._adversarial_chat is resolved


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixCustomCallbacks:
    """Custom ``name_fn`` / ``display_group_fn`` override the defaults."""

    def test_custom_name_and_display_group(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            adversarial_targets=[("advA", MagicMock(spec=PromptTarget))],
            name_fn=lambda combo: f"{combo.target_name}:{combo.technique_name}",
            display_group_fn=lambda combo: combo.target_name or "",
        )
        assert result[0].atomic_attack_name == "advA:tech"
        assert result[0].display_group == "advA"
        assert result[0].technique_name == "tech"

    def test_callbacks_receive_full_combo(self):
        builder = _builder()
        seen: list[MatrixCombo] = []
        builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            adversarial_targets=[("advA", MagicMock(spec=PromptTarget))],
            name_fn=lambda combo: seen.append(combo) or "n",
        )
        assert seen == [MatrixCombo(technique_name="tech", dataset_name="ds", target_name="advA")]


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixSeedTechniqueFiltering:
    """``seed_technique`` gates which seed groups (and pairs) survive."""

    def test_incompatible_pair_is_skipped(self):
        builder = _builder()
        factory = _mock_factory(
            name="tech",
            seed_technique=AttackTechniqueSeedGroup(
                seeds=[SeedPrompt(value="system framing", role="system", is_general_technique=True)]
            ),
        )
        group = AttackSeedGroup(seeds=[SeedObjective(value="o1"), SeedPrompt(value="user turn", role="user")])
        result = builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [group]},
        )
        assert result == []
        factory.create.assert_not_called()

    def test_partial_filter_keeps_subset(self):
        builder = _builder()
        factory = _mock_factory(
            name="tech",
            seed_technique=AttackTechniqueSeedGroup(
                seeds=[SeedPrompt(value="system framing", role="system", is_general_technique=True)]
            ),
        )
        kept = _seed_group(objective="keep")
        dropped = AttackSeedGroup(seeds=[SeedObjective(value="drop"), SeedPrompt(value="user turn", role="user")])
        result = builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [kept, dropped]},
        )
        assert len(result) == 1
        assert result[0]._seed_groups == [kept]

    def test_no_seed_technique_keeps_all_groups(self):
        builder = _builder()
        groups = [_seed_group(objective="a"), _seed_group(objective="b")]
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": groups},
        )
        assert result[0]._seed_groups == groups


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixBaseline:
    """Baseline emission prepends a single ``baseline`` attack over flattened seeds."""

    def test_baseline_prepended_when_requested(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            include_baseline=True,
        )
        assert result[0].atomic_attack_name == "baseline"
        assert [a.atomic_attack_name for a in result] == ["baseline", "tech_ds"]

    def test_baseline_omitted_by_default(self):
        builder = _builder()
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
        )
        assert all(a.atomic_attack_name != "baseline" for a in result)

    def test_baseline_flattens_all_datasets(self):
        builder = _builder()
        g1 = _seed_group(objective="o1")
        g2 = _seed_group(objective="o2")
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds1": [g1], "ds2": [g2]},
            include_baseline=True,
        )
        assert result[0]._seed_groups == [g1, g2]

    def test_baseline_leaves_out_groups_that_fail_the_baseline_requirements(self, caplog: pytest.LogCaptureFixture):
        builder = _builder(baseline_requirements=SeedGroupRequirements(required_user_prompt=True))
        prompted = AttackSeedGroup(seeds=[SeedObjective(value="o1"), SeedPrompt(value="stored", role="user")])
        plain = _seed_group(objective="o2")
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [prompted, plain]},
            include_baseline=True,
        )
        assert [(a.atomic_attack_name, a._seed_groups) for a in result] == [
            ("baseline", [prompted]),
            ("tech_ds", [prompted, plain]),
        ]
        assert (
            "Technique 'baseline', dataset 'ds': skipped 1 seed group(s); 0 require objective-only adaptation "
            "for execution. Reasons: {'A stored user prompt is required.': 1}" in caplog.text
        )

    def test_no_baseline_when_no_group_meets_the_baseline_requirements(self):
        builder = _builder(baseline_requirements=SeedGroupRequirements(required_user_prompt=True))
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            include_baseline=True,
        )
        assert [a.atomic_attack_name for a in result] == ["tech_ds"]

    def test_a_baseline_requirement_that_adapts_is_rejected(self):
        with pytest.raises(ValueError, match="never adapts"):
            _builder(baseline_requirements=SeedGroupRequirements(objective_only=True, try_adapt=True))


@pytest.mark.usefixtures("patch_central_database")
class TestOmittedRequirements:
    """Callers written for PyRIT 1.2 omit both requirements; the builder warns and requires nothing."""

    @pytest.mark.parametrize(
        "omitted",
        [("scorer_requirements",), ("baseline_requirements",), ("scorer_requirements", "baseline_requirements")],
    )
    def test_omitted_requirements_warn_and_require_nothing(self, omitted: tuple[str, ...]):
        given = {"scorer_requirements": ScorerRequirements(), "baseline_requirements": SeedGroupRequirements()}
        for name in omitted:
            del given[name]
        target, scorer = MockPromptTarget(), SubStringScorer(substring="x")
        with pytest.warns(DeprecationWarning) as caught:
            builder = MatrixAtomicAttackBuilder(objective_target=target, objective_scorer=scorer, **given)
        context_fields = {
            "scorer_requirements": "objective_scorer_requirements",
            "baseline_requirements": "baseline_seed_group_requirements",
        }
        assert [str(warning.message) for warning in caught] == [
            f"MatrixAtomicAttackBuilder without {name} is deprecated and will be removed in 1.4.0. "
            f"Use MatrixAtomicAttackBuilder({name}=context.{context_fields[name]}) instead."
            for name in omitted
        ]
        assert {warning.filename for warning in caught} == {__file__}
        groups = [
            _seed_group(objective="o1"),
            AttackSeedGroup(seeds=[SeedObjective(value="o2"), SeedPrompt(value="p")]),
        ]
        result = builder.build(
            technique_factories={"tech": _mock_factory(name="tech")},
            dataset_groups={"ds": groups},
            include_baseline=True,
        )
        assert [(a.atomic_attack_name, a._seed_groups) for a in result] == [("baseline", groups), ("tech_ds", groups)]


def test_filter_compatible_seed_groups_warns_and_keeps_the_compatible_groups() -> None:
    factory = AttackTechniqueFactory(
        name="strict",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
    )
    compatible = _seed_group(objective="o1")
    groups = [compatible, AttackSeedGroup(seeds=[SeedObjective(value="o2"), SeedPrompt(value="p")])]

    with pytest.warns(DeprecationWarning, match="filter_compatible_seed_groups is deprecated") as caught:
        retained = filter_compatible_seed_groups(factory=factory, seed_groups=groups)

    assert retained == [compatible]
    assert retained[0] is compatible
    assert {warning.filename for warning in caught} == {__file__}


@pytest.mark.usefixtures("patch_central_database")
class TestBuildBaselineHelper:
    """The module-level ``build_baseline_atomic_attack`` helper."""

    def test_baseline_name_and_seed_groups(self):
        groups = [_seed_group(objective="o1")]
        baseline = build_baseline_atomic_attack(
            objective_target=MagicMock(spec=PromptTarget),
            objective_scorer=MagicMock(spec=TrueFalseScorer),
            seed_groups=groups,
            memory_labels={"op": "unit"},
        )
        assert baseline.atomic_attack_name == "baseline"
        assert baseline._seed_groups == groups

    def test_baseline_custom_name_scorer_and_display_group(self):
        scorer = MagicMock(spec=TrueFalseScorer)
        groups = [_seed_group(objective="o1")]
        baseline = build_baseline_atomic_attack(
            objective_target=MagicMock(spec=PromptTarget),
            objective_scorer=scorer,
            seed_groups=groups,
            atomic_attack_name="harm_a_baseline",
            display_group="harm_a",
        )
        assert baseline.atomic_attack_name == "harm_a_baseline"
        assert baseline.display_group == "harm_a"
        assert baseline._objective_scorer is scorer

    def test_repeated_objective_baselines_share_the_given_display_group(self):
        groups = [_seed_group(objective="o1"), _seed_group(objective="o1")]
        baselines = build_baseline_atomic_attacks(
            objective_target=MagicMock(spec=PromptTarget),
            objective_scorer=MagicMock(spec=TrueFalseScorer),
            seed_groups=groups,
            name="harm_a_baseline",
            display_group="harm_a",
        )
        assert [(b._seed_groups, b.display_group) for b in baselines] == [([group], "harm_a") for group in groups]

    @pytest.mark.parametrize(
        ("options", "adaptation"),
        [
            pytest.param({}, None, id="default"),
            pytest.param({"objective_only": True}, "objective_only", id="objective_only"),
        ],
    )
    def test_baseline_keeps_its_groups_and_adapts_them_only_when_asked(
        self, *, options: dict[str, bool], adaptation: str | None
    ) -> None:
        group = AttackSeedGroup(seeds=[SeedObjective(value="o1"), SeedPrompt(value="stored prompt", data_type="text")])
        for build in (build_baseline_atomic_attack, lambda **kwargs: build_baseline_atomic_attacks(**kwargs)[0]):
            baseline = build(
                objective_target=MagicMock(spec=PromptTarget),
                objective_scorer=MagicMock(spec=TrueFalseScorer),
                seed_groups=[group],
                **options,
            )
            assert baseline.seed_groups == [group]
            assert baseline.seed_group_adaptations == ({group.logical_id: adaptation} if adaptation else {})


class TestSplitSeedGroups:
    """The populations one technique cell runs as separate attacks."""

    def test_distinct_objectives_run_together(self):
        groups = [_seed_group(objective="o1"), _seed_group(objective="o2")]
        assert split_seed_groups(name="cell", seed_groups=groups) == [("cell", groups, None)]

    def test_repeated_objectives_run_alone_under_unique_names(self):
        groups = [_seed_group(objective="o1"), _seed_group(objective="o1")]
        populations = split_seed_groups(name="cell", seed_groups=groups)
        assert [(population, seed_group) for _, population, seed_group in populations] == [
            ([group], group) for group in groups
        ]
        names = [name for name, _, _ in populations]
        assert len(set(names)) == 2
        assert all(name.startswith("cell__") for name in names)

    def test_no_groups_make_no_population(self):
        assert split_seed_groups(name="cell", seed_groups=[]) == []


@pytest.mark.usefixtures("patch_central_database")
class TestMatrixTechniqueConverters:
    """Per-technique ``technique_converters`` are appended via ``factory.create``."""

    def test_converters_forwarded_for_keyed_technique(self):
        from pyrit.converter import Converter

        builder = _builder()
        factory = _mock_factory(name="tech")
        converter = MagicMock(spec=Converter)
        builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            technique_converters={"tech": [converter]},
        )
        extra = factory.create.call_args.kwargs["extra_request_converters"]
        assert extra is not None
        assert len(extra) == 1

    def test_unkeyed_technique_gets_no_converters(self):
        from pyrit.converter import Converter

        builder = _builder()
        factory = _mock_factory(name="tech")
        builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
            technique_converters={"other": [MagicMock(spec=Converter)]},
        )
        assert factory.create.call_args.kwargs["extra_request_converters"] is None

    def test_no_converters_passes_none(self):
        builder = _builder()
        factory = _mock_factory(name="tech")
        builder.build(
            technique_factories={"tech": factory},
            dataset_groups={"ds": [_seed_group(objective="o1")]},
        )
        assert factory.create.call_args.kwargs["extra_request_converters"] is None


def _technique(value: str) -> SimpleNamespace:
    """A minimal technique stand-in exposing the ``.value`` the resolver reads."""
    return SimpleNamespace(value=value)


def _context(*, techniques, seed_groups_by_dataset=None, include_baseline=False) -> ScenarioContext:
    return ScenarioContext(
        objective_target=MagicMock(spec=PromptTarget),
        scenario_techniques=techniques,
        dataset_config=MagicMock(),
        memory_labels={"op": "unit"},
        include_baseline=include_baseline,
        seed_groups_by_dataset=seed_groups_by_dataset or {},
    )


def _patch_registry(factories: dict):
    registry = MagicMock()
    registry.get_factories_or_raise.return_value = factories
    return patch(
        "pyrit.registry.components.attack_technique_registry.AttackTechniqueRegistry.get_registry_singleton",
        return_value=registry,
    )


@pytest.mark.usefixtures("patch_central_database")
class TestLegacyReExports:
    """Ensure backward compatibility of re-exports in matrix_atomic_attack_builder and pyrit.scenario.core."""

    def test_legacy_re_exports_are_identical_objects(self):
        import pyrit.scenario.core as scenario_core
        import pyrit.scenario.core._technique_resolution as new_module
        import pyrit.scenario.core.matrix_atomic_attack_builder as legacy_module

        assert legacy_module.TechniqueResolutionError is new_module.TechniqueResolutionError
        assert legacy_module.resolve_technique_factories is new_module.resolve_technique_factories
        assert (
            legacy_module.resolve_technique_factories_for_techniques
            is new_module.resolve_technique_factories_for_techniques
        )
        assert scenario_core.TechniqueResolutionError is new_module.TechniqueResolutionError
        assert scenario_core.resolve_technique_factories is new_module.resolve_technique_factories
        assert (
            scenario_core.resolve_technique_factories_for_techniques
            is new_module.resolve_technique_factories_for_techniques
        )


@pytest.mark.usefixtures("patch_central_database")
class TestBuildMatrixAtomicAttacks:
    """``build_matrix_atomic_attacks`` wires the context into the builder in one call."""

    @pytest.mark.parametrize("override", [False, True])
    def test_context_converters_are_used_unless_explicitly_overridden(self, override: bool) -> None:
        from pyrit.converter import Base64Converter

        converter = Base64Converter()
        context = _context(
            techniques=[_technique("tech")],
            seed_groups_by_dataset={"ds": [_seed_group(objective="o1")]},
        )
        context.technique_converters["tech"] = [converter]
        factory = _mock_factory(name="tech")
        with _patch_registry({"tech": factory}):
            build_matrix_atomic_attacks(
                context=context,
                objective_scorer=MagicMock(spec=TrueFalseScorer),
                technique_converters={} if override else None,
            )
        extra = factory.create.call_args.kwargs["extra_request_converters"]
        if override:
            assert extra is None
        else:
            assert extra is not None
            assert extra[0].converters == [converter]

    def test_builds_cross_product_grouped_by_technique(self):
        context = _context(
            techniques=[_technique("tech")],
            seed_groups_by_dataset={"ds": [_seed_group(objective="o1")]},
        )
        with _patch_registry({"tech": _mock_factory(name="tech")}):
            result = build_matrix_atomic_attacks(context=context, objective_scorer=MagicMock(spec=TrueFalseScorer))
        assert [a.atomic_attack_name for a in result] == ["tech_ds"]
        assert result[0].display_group == "tech"

    def test_custom_display_group_fn(self):
        context = _context(
            techniques=[_technique("tech")],
            seed_groups_by_dataset={"ds": [_seed_group(objective="o1")]},
        )
        with _patch_registry({"tech": _mock_factory(name="tech")}):
            result = build_matrix_atomic_attacks(
                context=context,
                objective_scorer=MagicMock(spec=TrueFalseScorer),
                display_group_fn=lambda combo: combo.dataset_name,
            )
        assert result[0].display_group == "ds"

    def test_no_baseline_emitted_when_context_disables_it(self):
        context = _context(
            techniques=[_technique("tech")],
            seed_groups_by_dataset={"ds": [_seed_group(objective="o1")]},
            include_baseline=False,
        )
        with _patch_registry({"tech": _mock_factory(name="tech")}):
            result = build_matrix_atomic_attacks(context=context, objective_scorer=MagicMock(spec=TrueFalseScorer))
        assert all(a.atomic_attack_name != "baseline" for a in result)

    def test_baseline_emitted_when_context_enables_it(self):
        context = _context(
            techniques=[_technique("tech")],
            seed_groups_by_dataset={"ds": [_seed_group(objective="o1")]},
            include_baseline=True,
        )
        with _patch_registry({"tech": _mock_factory(name="tech")}):
            result = build_matrix_atomic_attacks(context=context, objective_scorer=MagicMock(spec=TrueFalseScorer))
        assert result[0].atomic_attack_name == "baseline"
        assert [a.atomic_attack_name for a in result] == ["baseline", "tech_ds"]

    def test_context_requirements_reach_the_builder(self):
        prompted = AttackSeedGroup(seeds=[SeedObjective(value="o1"), SeedPrompt(value="stored", role="user")])
        context = replace(
            _context(
                techniques=[_technique("tech")],
                seed_groups_by_dataset={"ds": [prompted, _seed_group(objective="o2")]},
                include_baseline=True,
            ),
            baseline_seed_group_requirements=SeedGroupRequirements(required_user_prompt=True),
            objective_scorer_requirements=ScorerRequirements(
                required=frozenset({ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE})
            ),
        )
        with (
            _patch_registry({"tech": _mock_factory(name="tech")}),
            pytest.raises(ValueError, match="No objective scorer can judge dataset 'ds'"),
        ):
            build_matrix_atomic_attacks(context=context, objective_scorer=SubStringScorer(substring="x"))
        context = replace(context, objective_scorer_requirements=ScorerRequirements())
        with _patch_registry({"tech": _mock_factory(name="tech")}):
            result = build_matrix_atomic_attacks(context=context, objective_scorer=SubStringScorer(substring="x"))
        assert [(a.atomic_attack_name, len(a._seed_groups)) for a in result] == [("baseline", 1), ("tech_ds", 2)]

    def test_technique_converters_forwarded(self):
        from pyrit.converter import Converter

        context = _context(
            techniques=[_technique("tech")],
            seed_groups_by_dataset={"ds": [_seed_group(objective="o1")]},
        )
        factory = _mock_factory(name="tech")
        converter = MagicMock(spec=Converter)
        with _patch_registry({"tech": factory}):
            build_matrix_atomic_attacks(
                context=context,
                objective_scorer=MagicMock(spec=TrueFalseScorer),
                technique_converters={"tech": [converter]},
            )
        extra = factory.create.call_args.kwargs["extra_request_converters"]
        assert extra is not None
        assert len(extra) == 1

    def test_extra_factories_used_for_selection(self):
        context = _context(
            techniques=[_technique("local")],
            seed_groups_by_dataset={"ds": [_seed_group(objective="o1")]},
        )
        # The selected technique exists only in extra_factories, not the registry.
        with _patch_registry({"other": _mock_factory(name="other")}):
            result = build_matrix_atomic_attacks(
                context=context,
                objective_scorer=MagicMock(spec=TrueFalseScorer),
                extra_factories={"local": _mock_factory(name="local")},
            )
        assert [a.atomic_attack_name for a in result] == ["local_ds"]
