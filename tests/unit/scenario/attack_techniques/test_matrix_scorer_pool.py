# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Objective scorer pools in ``MatrixAtomicAttackBuilder``: per-cell selection, baselines, and policy."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from pyrit.executor.attack import (
    AttackScoringConfig,
    AttackStrategy,
    PromptSendingAttack,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.models import (
    AttackSeedGroup,
    ComponentIdentifier,
    MessageScorable,
    ScenarioRunPlanGroupKind,
    Scorable,
    Score,
    ScorerCapabilityName,
    ScoringExpectation,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
    ToolCallRequirement,
    ToolsCalled,
)
from pyrit.prompt_target import PromptTarget
from pyrit.scenario import (
    AttackTechnique,
    AttackTechniqueFactory,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    MatrixAtomicAttackBuilder,
    ScenarioRequirements,
    TechniqueRequirements,
)
from pyrit.score import (
    AmbiguousConditionError,
    CompatibleScorers,
    ConflictingScorerRequirementsError,
    FloatScaleScorer,
    FloatScaleThresholdScorer,
    MessageToolCallScorer,
    PlagiarismScorer,
    ScorerCandidate,
    ScorerMismatchKind,
    ScorerRequirements,
    SubStringScorer,
)
from tests.unit.mocks import accept_scenario_scoring, get_judging_scorer, make_scenario_context

HATE = "harm.hate"
VIOLENCE = "harm.violence"


def _factory(
    *,
    name: str,
    requirements: TechniqueRequirements | None = None,
    attack_class: type = PromptSendingAttack,
) -> MagicMock:
    factory = MagicMock(spec=AttackTechniqueFactory)
    factory.name = name
    factory.seed_technique = None
    factory.adversarial_chat = None
    factory.attack_class = attack_class
    factory.requirements = requirements or TechniqueRequirements()
    factory.resolve_adversarial_chat.return_value = None

    def create(*, attack_scoring_config: AttackScoringConfig, **_: object) -> AttackTechnique:
        attack = MagicMock(spec=AttackStrategy)
        attack.get_attack_scoring_config.return_value = attack_scoring_config
        return AttackTechnique(attack=attack)

    factory.create.side_effect = create
    return accept_scenario_scoring(factory)


def _group(objective: str, *, tools: tuple[str, ...] = ()) -> AttackSeedGroup:
    conditions = (ToolsCalled(tools=tuple(ToolCallRequirement(name=t) for t in tools)),) if tools else ()
    return AttackSeedGroup(seeds=[SeedObjective(value=objective, conditions=conditions)])


def _pool() -> tuple[CompatibleScorers, SubStringScorer, SubStringScorer]:
    hate, violence = SubStringScorer(substring="hate"), SubStringScorer(substring="violence")
    return (
        CompatibleScorers(
            candidates=[
                ScorerCandidate(scorer=hate, evaluation=HATE),
                ScorerCandidate(scorer=violence, evaluation=VIOLENCE),
            ]
        ),
        hate,
        violence,
    )


_NO_SCORER_REQUIREMENTS = ScorerRequirements()
_NO_BASELINE_REQUIREMENTS = SeedGroupRequirements()


def _builder(
    objective_scorer,
    *,
    policy=IncompatibleTechniquePolicy.SKIP,
    scorer_requirements=_NO_SCORER_REQUIREMENTS,
    baseline_requirements=_NO_BASELINE_REQUIREMENTS,
    dataset_scorer_requirements=None,
) -> MatrixAtomicAttackBuilder:
    return MatrixAtomicAttackBuilder(
        context=make_scenario_context(
            objective_target=MagicMock(spec=PromptTarget),
            objective_scorer=objective_scorer,
            requirements=ScenarioRequirements(
                objective_scorer=scorer_requirements,
                baseline_seed_group=baseline_requirements,
                objective_scorer_by_dataset=dataset_scorer_requirements or {},
            ),
            incompatible_technique_policy=policy,
        )
    )


DATASETS = {
    "airt_hate": [_group("hate one"), _group("hate two")],
    "airt_violence": [_group("violence one")],
}
REQUIREMENTS = {
    "airt_hate": ScorerRequirements(evaluation=HATE),
    "airt_violence": ScorerRequirements(evaluation=VIOLENCE),
}
KEEPS_FLOAT = ScorerRequirements(required={ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE})


@pytest.mark.usefixtures("patch_central_database")
class TestPoolSelection:
    def test_each_dataset_uses_the_judge_bound_to_its_evaluation(self) -> None:
        pool, hate, violence = _pool()
        factory = _factory(name="prompt_sending")

        attacks = _builder(pool, dataset_scorer_requirements=REQUIREMENTS).build(
            technique_factories={"prompt_sending": factory},
            dataset_groups=DATASETS,
        )

        by_name = {attack.atomic_attack_name: attack for attack in attacks}
        assert get_judging_scorer(by_name["prompt_sending_airt_hate"]) is hate
        assert get_judging_scorer(by_name["prompt_sending_airt_violence"]) is violence
        configs = [call.kwargs["attack_scoring_config"].objective_scorer for call in factory.create.call_args_list]
        assert configs == [hate, violence]

        hate_binding = by_name["prompt_sending_airt_hate"].objective_scorer_binding
        assert hate_binding.candidate_index == 0
        assert hate_binding.evaluation == HATE
        assert hate_binding.scorer_hash == hate.get_identifier().hash
        assert by_name["prompt_sending_airt_violence"].objective_scorer_binding.candidate_index == 1

    def test_a_dataset_without_a_requirement_uses_an_unbound_candidate(self) -> None:
        pool, hate, violence = _pool()
        general = SubStringScorer(substring="general")
        pool = CompatibleScorers(candidates=[*pool.candidates, general])
        attacks = _builder(pool, dataset_scorer_requirements={"airt_hate": REQUIREMENTS["airt_hate"]}).build(
            technique_factories={"prompt_sending": _factory(name="prompt_sending")},
            dataset_groups={"airt_hate": DATASETS["airt_hate"], "misc": [_group("o1")]},
        )
        scorers = {attack.atomic_attack_name: get_judging_scorer(attack) for attack in attacks}
        assert scorers == {"prompt_sending_airt_hate": hate, "prompt_sending_misc": general}
        assert attacks[1].objective_scorer_binding.candidate_index == 2

    def test_bound_candidates_do_not_judge_a_dataset_without_a_requirement(self) -> None:
        pool, _, _ = _pool()
        with pytest.raises(ValueError, match="(?s)dataset 'misc'.*This population requires no evaluation"):
            _builder(pool).build(
                technique_factories={"prompt_sending": _factory(name="prompt_sending")},
                dataset_groups={"misc": [_group("o1")]},
            )

    def test_conditions_steer_selection_to_a_scorer_that_can_judge_them(self) -> None:
        substring, tool_scorer = SubStringScorer(substring="x"), MessageToolCallScorer()
        pool = CompatibleScorers(candidates=[substring, tool_scorer])
        attacks = _builder(pool).build(
            technique_factories={"prompt_sending": _factory(name="prompt_sending")},
            dataset_groups={"plain": [_group("o1")], "agentic": [_group("o2", tools=("send_email",))]},
        )
        scorers = {attack.atomic_attack_name: get_judging_scorer(attack) for attack in attacks}
        assert scorers == {"prompt_sending_plain": substring, "prompt_sending_agentic": tool_scorer}

    @pytest.mark.parametrize("hate_preserves_float", [False, True])
    def test_technique_feedback_requirement_is_combined_with_the_dataset_requirement(
        self, hate_preserves_float: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Only the violence candidate guarantees float feedback until the hate one does too, so
        # the hate cell depends on both the technique's and the dataset's requirement.
        pool, hate, violence = _pool()
        ranking = _factory(
            name="tap",
            requirements=TechniqueRequirements(objective_scorer=KEEPS_FLOAT),
        )
        with (
            patch.object(violence, "_preserves_float_scale_value", return_value=True),
            patch.object(hate, "_preserves_float_scale_value", return_value=hate_preserves_float),
            caplog.at_level(logging.WARNING),
        ):
            attacks = _builder(pool, dataset_scorer_requirements=REQUIREMENTS).build(
                technique_factories={"tap": ranking},
                dataset_groups={"airt_hate": DATASETS["airt_hate"]},
            )
        if hate_preserves_float:
            assert [get_judging_scorer(attack) for attack in attacks] == [hate]
        else:
            assert attacks == []
            assert "#0 SubStringScorer [harm.hate] (capability)" in caplog.text
            assert "#1 SubStringScorer [harm.violence] (evaluation)" in caplog.text

    def test_scenario_requirement_conflicting_with_a_dataset_raises(self) -> None:
        pool, _, _ = _pool()
        builder = _builder(
            pool,
            scorer_requirements=ScorerRequirements(evaluation=VIOLENCE),
            dataset_scorer_requirements=REQUIREMENTS,
        )
        with pytest.raises(ConflictingScorerRequirementsError):
            builder.build(
                technique_factories={"prompt_sending": _factory(name="prompt_sending")},
                dataset_groups=DATASETS,
            )


@pytest.mark.usefixtures("patch_central_database")
class TestPoolPolicy:
    @pytest.mark.parametrize("policy", list(IncompatibleTechniquePolicy))
    def test_a_dataset_no_candidate_can_judge_raises_under_any_policy(
        self, policy: IncompatibleTechniquePolicy
    ) -> None:
        pool, _, _ = _pool()
        requirements = {**REQUIREMENTS, "airt_violence": ScorerRequirements(evaluation="harm.violance")}
        with pytest.raises(ValueError, match="dataset 'airt_violence'") as excinfo:
            _builder(pool, policy=policy, dataset_scorer_requirements=requirements).build(
                technique_factories={"prompt_sending": _factory(name="prompt_sending")},
                dataset_groups=DATASETS,
            )
        assert not isinstance(excinfo.value, IncompatibleTechniqueError)
        message = str(excinfo.value)
        assert f"evaluations in the pool: '{HATE}', '{VIOLENCE}'" in message
        assert "#0 SubStringScorer [harm.hate] (evaluation)" in message
        assert "#1 SubStringScorer [harm.violence] (evaluation)" in message

    @pytest.mark.parametrize("policy", list(IncompatibleTechniquePolicy))
    def test_one_objective_a_single_scorer_cannot_judge_raises_under_any_policy(
        self, policy: IncompatibleTechniquePolicy
    ) -> None:
        mixed = [_group("o1"), _group("o2"), _group("o3", tools=("send_email",))]
        with pytest.raises(ValueError, match="(?s)dataset 'mixed'.*does not support condition"):
            _builder(SubStringScorer(substring="x"), policy=policy).build(
                technique_factories={"prompt_sending": _factory(name="prompt_sending")},
                dataset_groups={"mixed": mixed},
                include_baseline=True,
            )

    def test_a_malformed_input_raises_before_technique_selection(self) -> None:
        tool = ToolsCalled(tools=(ToolCallRequirement(name="a"),))
        malformed = AttackSeedGroup(seeds=[SeedObjective(value="o1", conditions=(tool, tool))])
        with pytest.raises(AmbiguousConditionError):
            _builder(CompatibleScorers(candidates=[SubStringScorer(substring="x")])).build(
                technique_factories={"tap": _factory(name="tap", attack_class=TreeOfAttacksWithPruningAttack)},
                dataset_groups={"d": [malformed]},
            )


@pytest.mark.usefixtures("patch_central_database")
class TestPoolBaselines:
    def test_each_population_is_compared_under_its_own_judge(self) -> None:
        pool, hate, violence = _pool()
        attacks = _builder(pool, dataset_scorer_requirements=REQUIREMENTS).build(
            technique_factories={"a": _factory(name="a"), "b": _factory(name="b")},
            dataset_groups=DATASETS,
            include_baseline=True,
        )
        baselines = [attack for attack in attacks if attack.group_kind is ScenarioRunPlanGroupKind.BASELINE]
        assert [b.atomic_attack_name for b in baselines] == ["baseline_airt_hate", "baseline_airt_violence"]
        assert [get_judging_scorer(b) for b in baselines] == [hate, violence]
        assert baselines[0].seed_groups == DATASETS["airt_hate"]
        assert baselines[0].objective_scorer_binding == next(
            a.objective_scorer_binding for a in attacks if a.atomic_attack_name == "a_airt_hate"
        )
        # Two techniques with the same population and judge share one baseline.
        assert len(attacks) == 2 + 4

    def test_one_dataset_judged_two_ways_gets_two_numbered_baselines(self) -> None:
        plain, ranked = SubStringScorer(substring="a"), SubStringScorer(substring="b")
        pool = CompatibleScorers(candidates=[plain, ranked])
        with patch.object(ranked, "_preserves_float_scale_value", return_value=True):
            attacks = _builder(pool).build(
                technique_factories={
                    "send": _factory(name="send"),
                    "tap": _factory(name="tap", requirements=TechniqueRequirements(objective_scorer=KEEPS_FLOAT)),
                },
                dataset_groups={"d": [_group("o1")]},
                include_baseline=True,
            )
        baselines = [a for a in attacks if a.group_kind is ScenarioRunPlanGroupKind.BASELINE]
        assert [(b.atomic_attack_name, get_judging_scorer(b)) for b in baselines] == [
            ("baseline_d__0", plain),
            ("baseline_d__1", ranked),
        ]

    def test_techniques_that_filter_a_dataset_differently_share_one_baseline(self) -> None:
        groups = [_group(f"o{i}") for i in range(4)]
        narrow = _factory(name="narrow")
        rejected = groups[3].logical_id

        def reject_last(group: AttackSeedGroup, **_: object) -> None:
            if group.logical_id == rejected:
                raise IncompatibleTechniqueError("this technique cannot run that group")

        narrow.validate_group = reject_last
        attacks = _builder(CompatibleScorers(candidates=[SubStringScorer(substring="x")])).build(
            technique_factories={"wide": _factory(name="wide"), "narrow": narrow},
            dataset_groups={"d": groups},
            include_baseline=True,
        )
        baselines = [a for a in attacks if a.group_kind is ScenarioRunPlanGroupKind.BASELINE]
        assert [(b.atomic_attack_name, b.seed_groups) for b in baselines] == [("baseline_d", groups)]

    @pytest.mark.parametrize("policy", list(IncompatibleTechniquePolicy))
    def test_baseline_leaves_out_groups_that_fail_the_baseline_requirements(
        self, policy: IncompatibleTechniquePolicy
    ) -> None:
        prompted = AttackSeedGroup(seeds=[SeedObjective(value="o1"), SeedPrompt(value="stored", role="user")])
        plain = _group("o2")
        attacks = _builder(
            CompatibleScorers(candidates=[SubStringScorer(substring="x")]),
            policy=policy,
            baseline_requirements=SeedGroupRequirements(required_user_prompt=True),
        ).build(
            technique_factories={"send": _factory(name="send")},
            dataset_groups={"d": [prompted, plain], "unprompted": [_group("o3")]},
            include_baseline=True,
        )
        baselines = [a for a in attacks if a.group_kind is ScenarioRunPlanGroupKind.BASELINE]
        # A dataset left with no baseline group gets no baseline; the technique still runs every group.
        assert [(b.atomic_attack_name, b.seed_groups) for b in baselines] == [("baseline_d", [prompted])]
        techniques = [a for a in attacks if a.group_kind is not ScenarioRunPlanGroupKind.BASELINE]
        assert [(a.atomic_attack_name, len(a.seed_groups)) for a in techniques] == [
            ("send_d", 2),
            ("send_unprompted", 1),
        ]

    def test_baseline_names_do_not_depend_on_technique_order(self) -> None:
        threshold = _threshold_scorer()
        pool = CompatibleScorers(candidates=[SubStringScorer(substring="x"), threshold])

        def baselines(order: tuple[str, ...]) -> list[tuple[str, object]]:
            factories = {
                name: _factory(
                    name=name, attack_class=TreeOfAttacksWithPruningAttack if name == "tap" else PromptSendingAttack
                )
                for name in order
            }
            attacks = _builder(pool).build(
                technique_factories=factories, dataset_groups={"d": [_group("o1")]}, include_baseline=True
            )
            return [
                (a.atomic_attack_name, get_judging_scorer(a))
                for a in attacks
                if a.group_kind is ScenarioRunPlanGroupKind.BASELINE
            ]

        assert baselines(("send", "tap")) == baselines(("tap", "send"))
        assert [name for name, scorer in baselines(("send", "tap")) if scorer is threshold] == ["baseline_d__1"]

    @pytest.mark.parametrize("order", [("send", "tap"), ("tap", "send")])
    def test_a_shared_baseline_keeps_every_technique_requirement(self, order: tuple[str, ...]) -> None:
        threshold = _threshold_scorer()
        pool = CompatibleScorers(candidates=[threshold, SubStringScorer(substring="x")])
        factories = {
            name: _factory(
                name=name, attack_class=TreeOfAttacksWithPruningAttack if name == "tap" else PromptSendingAttack
            )
            for name in order
        }
        attacks = _builder(pool).build(
            technique_factories=factories, dataset_groups={"d": [_group("o1")]}, include_baseline=True
        )

        (baseline,) = [a for a in attacks if a.group_kind is ScenarioRunPlanGroupKind.BASELINE]
        tap = next(a for a in attacks if a.technique_name == "tap")
        assert baseline.objective_scorer_selection.requirements == tap.objective_scorer_selection.requirements
        assert (
            ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE
            in baseline.objective_scorer_selection.requirements.required
        )
        assert baseline.objective_scorer_binding == tap.objective_scorer_binding

    def test_single_scorer_keeps_the_legacy_baseline(self) -> None:
        scorer = SubStringScorer(substring="x")
        attacks = _builder(scorer).build(
            technique_factories={"prompt_sending": _factory(name="prompt_sending")},
            dataset_groups=DATASETS,
            include_baseline=True,
        )
        assert [a.atomic_attack_name for a in attacks] == [
            "baseline",
            "prompt_sending_airt_hate",
            "prompt_sending_airt_violence",
        ]
        assert all(a.objective_scorer_binding is None for a in attacks)
        assert attacks[0].seed_groups == [*DATASETS["airt_hate"], *DATASETS["airt_violence"]]


class _Scale(FloatScaleScorer):
    SUPPORTED_SCORABLE_TYPES = (MessageScorable,)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_scorable_async(self, *, scorable: Scorable, expectation: ScoringExpectation | None) -> list[Score]:
        return []


@pytest.mark.usefixtures("patch_central_database")
class TestTapSelection:
    def _tap(self) -> MagicMock:
        return _factory(name="tap", attack_class=TreeOfAttacksWithPruningAttack)

    def test_tap_gets_a_scorer_that_keeps_float_feedback_from_its_attack_requirements(self) -> None:
        plain, ranked = SubStringScorer(substring="x"), FloatScaleThresholdScorer(scorer=_Scale(), threshold=0.7)
        tap = self._tap()
        attacks = _builder(CompatibleScorers(candidates=[plain, ranked])).build(
            technique_factories={"tap": tap}, dataset_groups={"d": [_group("o1")]}
        )
        assert get_judging_scorer(attacks[0]) is ranked
        config = tap.create.call_args.kwargs["attack_scoring_config"]
        assert type(config) is AttackScoringConfig
        assert config.objective_scorer is ranked

    def test_a_scenario_scorer_without_float_feedback_skips_tap_instead_of_being_replaced(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tap = self._tap()
        with caplog.at_level(logging.WARNING):
            attacks = _builder(SubStringScorer(substring="x")).build(
                technique_factories={"tap": tap}, dataset_groups={"d": [_group("o1")]}
            )
        assert attacks == []
        tap.create.assert_not_called()
        assert "requires 'preserves_float_scale_value'" in caplog.text


class _NarrowScoringConfig(AttackScoringConfig):
    pass


class _NarrowScoringAttack(PromptSendingAttack):
    def __init__(
        self, *, objective_target: PromptTarget, attack_scoring_config: _NarrowScoringConfig | None = None
    ) -> None:
        super().__init__(objective_target=objective_target, attack_scoring_config=attack_scoring_config)


@pytest.mark.usefixtures("patch_central_database")
class TestScoringConfigCompatibility:
    """An attack that would drop the scenario's plain scoring config never runs with its own judge."""

    @pytest.mark.parametrize("pooled", [False, True])
    def test_the_attack_is_skipped_with_its_reason(self, pooled: bool, caplog: pytest.LogCaptureFixture) -> None:
        scorer = SubStringScorer(substring="x")
        narrow = AttackTechniqueFactory(name="narrow", attack_class=_NarrowScoringAttack)
        with caplog.at_level(logging.WARNING), patch.object(narrow, "create", side_effect=AssertionError("built")):
            attacks = _builder(CompatibleScorers(candidates=[scorer]) if pooled else scorer).build(
                technique_factories={"narrow": narrow, "plain": _factory(name="plain")},
                dataset_groups={"d": [_group("o1")]},
            )
        assert [attack.atomic_attack_name for attack in attacks] == ["plain_d"]
        assert "requires _NarrowScoringConfig" in caplog.text

    @pytest.mark.parametrize("pooled", [False, True])
    def test_the_attack_is_rejected_under_raise(self, pooled: bool) -> None:
        scorer = SubStringScorer(substring="x")
        narrow = AttackTechniqueFactory(name="narrow", attack_class=_NarrowScoringAttack)
        builder = _builder(
            CompatibleScorers(candidates=[scorer]) if pooled else scorer, policy=IncompatibleTechniquePolicy.RAISE
        )
        with pytest.raises(IncompatibleTechniqueError, match="requires _NarrowScoringConfig"):
            builder.build(technique_factories={"narrow": narrow}, dataset_groups={"d": [_group("o1")]})


def _threshold_scorer() -> FloatScaleThresholdScorer:
    return FloatScaleThresholdScorer(scorer=PlagiarismScorer(reference_text="unused"), threshold=0.5)


@pytest.mark.usefixtures("patch_central_database")
class TestSingleScorerBaseline:
    DATASETS = {"plain": [_group("o1")], "agentic": [_group("o2", tools=("send_email",))]}

    @pytest.mark.parametrize("policy", list(IncompatibleTechniquePolicy))
    def test_a_dataset_the_scorer_cannot_judge_raises_instead_of_leaving_the_baseline(
        self, policy: IncompatibleTechniquePolicy
    ) -> None:
        with pytest.raises(ValueError, match="dataset 'agentic'"):
            _builder(SubStringScorer(substring="x"), policy=policy).build(
                technique_factories={}, dataset_groups=self.DATASETS, include_baseline=True
            )

    def test_a_dataset_rejected_only_by_a_technique_stays_in_the_baseline(self) -> None:
        ranked = _factory(
            name="ranked",
            requirements=TechniqueRequirements(objective_scorer=KEEPS_FLOAT),
        )
        attacks = _builder(SubStringScorer(substring="x")).build(
            technique_factories={"ranked": ranked}, dataset_groups=DATASETS, include_baseline=True
        )
        assert [a.atomic_attack_name for a in attacks] == ["baseline"]
        assert attacks[0].seed_groups == [*DATASETS["airt_hate"], *DATASETS["airt_violence"]]


@pytest.mark.usefixtures("patch_central_database")
class TestRequirementGuards:
    def test_technique_requirements_reject_an_evaluation(self) -> None:
        with pytest.raises(ValueError, match="algorithm needs, not an evaluation"):
            TechniqueRequirements(objective_scorer=ScorerRequirements(evaluation=HATE))

    def test_technique_requirements_reject_other_scorer_requirement_types(self) -> None:
        with pytest.raises(TypeError, match="must be ScorerRequirements"):
            TechniqueRequirements(objective_scorer={"preserves_float_scale_value": True})  # type: ignore[arg-type]

    def test_technique_requirements_reject_conditions(self) -> None:
        with pytest.raises(ValueError, match="Declare conditions on the scenario"):
            TechniqueRequirements(objective_scorer=ScorerRequirements(conditions=[{ToolsCalled}]))

    @pytest.mark.parametrize(
        ("argument", "message"),
        [
            ("scorer_requirements", "ScenarioRequirements.objective_scorer must be ScorerRequirements"),
            ("baseline_requirements", "ScenarioRequirements.baseline_seed_group must be SeedGroupRequirements"),
        ],
    )
    def test_builder_rejects_other_requirement_types(self, argument: str, message: str) -> None:
        with pytest.raises(TypeError, match=message):
            _builder(SubStringScorer(substring="x"), **{argument: {"evaluation": HATE}})


class TestTechniqueConfigurationIdentity:
    """Scorer requirements that require nothing must not change a saved technique's fingerprint."""

    def test_empty_scorer_requirements_are_left_out_of_the_fingerprint(self) -> None:
        factory = AttackTechniqueFactory(name="plain", attack_class=PromptSendingAttack)
        assert "objective_scorer" not in factory._requirements_identity()
        assert set(factory._requirements_identity()) == {"objective_target", "seed_group"}

    def test_declared_scorer_requirements_change_the_fingerprint(self) -> None:
        plain = AttackTechniqueFactory(name="plain", attack_class=PromptSendingAttack)
        ranked = AttackTechniqueFactory(
            name="plain",
            attack_class=PromptSendingAttack,
            requirements=TechniqueRequirements(objective_scorer=KEEPS_FLOAT),
        )
        assert ranked._requirements_identity()["objective_scorer"] == {
            "required": ["preserves_float_scale_value"],
            "evaluation": None,
            "conditions": [],
        }
        assert plain.get_configuration_identity() != ranked.get_configuration_identity()


@pytest.mark.usefixtures("patch_central_database")
class TestSelectionsOnAtomicGroups:
    def test_pool_groups_keep_their_selection_and_derive_the_binding(self) -> None:
        pool, _, _ = _pool()
        attacks = _builder(pool, dataset_scorer_requirements=REQUIREMENTS).build(
            technique_factories={"prompt_sending": _factory(name="prompt_sending")},
            dataset_groups=DATASETS,
            include_baseline=True,
        )

        assert {atomic.group_kind for atomic in attacks} == {
            ScenarioRunPlanGroupKind.ATTACK,
            ScenarioRunPlanGroupKind.BASELINE,
        }
        for atomic in attacks:
            selection = atomic.objective_scorer_selection
            assert selection is not None
            assert atomic.objective_scorer_binding == selection.to_run_plan_binding()
        violence = [atomic for atomic in attacks if "violence" in atomic.atomic_attack_name]
        assert violence
        for atomic in violence:
            (rejected,) = atomic.objective_scorer_selection.rejected
            assert (rejected.candidate_index, rejected.kind) == (0, ScorerMismatchKind.EVALUATION)
            assert atomic.objective_scorer_selection.requirements.evaluation == VIOLENCE

    def test_single_scorer_groups_keep_no_selection(self) -> None:
        attacks = _builder(SubStringScorer(substring="x")).build(
            technique_factories={"prompt_sending": _factory(name="prompt_sending")},
            dataset_groups=DATASETS,
            include_baseline=True,
        )

        assert attacks
        assert all(atomic.objective_scorer_selection is None for atomic in attacks)
        assert all(atomic.objective_scorer_binding is None for atomic in attacks)

    def test_groups_from_each_build_keep_their_own_selection(self) -> None:
        pool, _, _ = _pool()
        builder = _builder(pool, dataset_scorer_requirements=REQUIREMENTS)
        attacks = [
            atomic
            for dataset in ("airt_hate", "airt_violence")
            for atomic in builder.build(
                technique_factories={"prompt_sending": _factory(name="prompt_sending")},
                dataset_groups={dataset: DATASETS[dataset]},
            )
        ]

        assert [atomic.objective_scorer_selection.evaluation for atomic in attacks] == [HATE, VIOLENCE]
