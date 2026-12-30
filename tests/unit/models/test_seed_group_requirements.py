# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from dataclasses import FrozenInstanceError
from unittest.mock import Mock, call

import pytest

from pyrit.models import (
    AttackSeedGroup,
    ChatMessageRole,
    Condition,
    MatchesObjective,
    SatisfiesRubric,
    SeedGroupCheck,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)


def test_empty_requirements_accept_additional_prompts() -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context")])

    assert SeedGroupRequirements().check(seed_group=group) == []


def test_required_user_prompt_is_checked() -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
    assert SeedGroupRequirements(required_user_prompt=True).check(seed_group=group) == [
        "A stored user prompt is required."
    ]


def test_required_user_prompt_changes_technique_identity() -> None:
    from pyrit.executor.attack import PromptSendingAttack
    from pyrit.scenario import AttackTechniqueFactory, TechniqueRequirements

    def factory(requirements: SeedGroupRequirements) -> AttackTechniqueFactory:
        return AttackTechniqueFactory(
            name="prompt",
            attack_class=PromptSendingAttack,
            requirements=TechniqueRequirements(seed_group=requirements),
        )

    assert SeedGroupRequirements(required_user_prompt=True).to_identity() == {
        **SeedGroupRequirements().to_identity(),
        "required_user_prompt": True,
    }
    default = factory(SeedGroupRequirements()).get_configuration_identity()
    plain = AttackTechniqueFactory(name="prompt", attack_class=PromptSendingAttack)
    assert plain.get_configuration_identity() == default
    assert factory(SeedGroupRequirements(required_user_prompt=True)).get_configuration_identity() != default


def test_owner_check_validates_the_whole_group_and_names_itself_in_identity() -> None:
    from unit.assert_mocks import make_assert_result

    from pyrit.models import AssertGroupMetadata

    requirements = SeedGroupRequirements(checks=(AssertGroupMetadata.seed_group_check(),))
    group = make_assert_result().seed_groups[0]
    assert requirements.check(seed_group=group) == []
    group.objective.metadata = {AssertGroupMetadata.METADATA_KEY: {}}
    [error] = requirements.check(seed_group=group)
    assert error.startswith("Requires valid ASSERT generation metadata and policy taxonomy (assert_generation): ")
    assert "validation error" in error
    assert requirements.to_identity()["checks"] == [{"name": "assert_generation", "version": 1}]


def test_default_requirement_identity_remains_unchanged() -> None:
    assert SeedGroupRequirements().to_identity() == {
        "objective_only": False,
        "try_adapt": False,
        "user_prompts_only": False,
    }


def test_keyed_check_distinguishes_a_missing_key_from_a_valid_null() -> None:
    validator = Mock(return_value=None)
    requirements = SeedGroupRequirements(
        checks=(
            SeedGroupCheck(
                name="nullable_reference",
                description="reference answer",
                validator=validator,
                objective_metadata_key="answer",
            ),
        )
    )
    nullable = AttackSeedGroup(seeds=[SeedObjective(value="objective", metadata={"answer": None})])
    missing = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
    assert requirements.check(seed_group=nullable) == []
    assert requirements.check(seed_group=missing) == [
        "Requires valid reference answer (nullable_reference): the objective has no 'answer' metadata."
    ]
    validator.assert_called_once_with(nullable)


@pytest.mark.parametrize("with_validator", [False, True])
def test_condition_typed_check_fails_an_objective_without_that_condition(with_validator: bool) -> None:
    validator = Mock(return_value=None)
    requirements = SeedGroupRequirements(
        checks=(
            SeedGroupCheck(
                name="rubric",
                description="grading rubric",
                validator=validator if with_validator else None,
                objective_condition_type=SatisfiesRubric,
            ),
        )
    )
    graded = AttackSeedGroup(seeds=[SeedObjective(value="objective", conditions=[SatisfiesRubric(rubric="Cites.")])])
    other = AttackSeedGroup(seeds=[SeedObjective(value="objective", conditions=[MatchesObjective()])])
    plain = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
    assert requirements.check(seed_group=graded) == []
    for group in (other, plain):
        assert requirements.check(seed_group=group) == [
            "Requires valid grading rubric (rubric): the objective has no SatisfiesRubric condition."
        ]
    # The validator runs only on groups that carry the condition.
    assert validator.call_args_list == ([call(graded)] if with_validator else [])


@pytest.mark.parametrize(
    ("hints", "error", "message"),
    [
        pytest.param({}, ValueError, "needs a validator", id="nothing_to_check"),
        pytest.param({"objective_condition_type": "satisfies_rubric"}, TypeError, "Condition subclass", id="name"),
        pytest.param({"objective_condition_type": Condition}, TypeError, "Condition subclass", id="abstract_root"),
        pytest.param({"objective_condition_type": SeedObjective}, TypeError, "Condition subclass", id="other_type"),
    ],
)
def test_check_needs_a_validator_or_a_hint_and_a_concrete_condition_type(
    hints: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        SeedGroupCheck(name="rubric", description="grading rubric", **hints)  # type: ignore[arg-type]


def test_check_without_a_key_runs_on_every_group() -> None:
    def require_two_prompts(group: AttackSeedGroup) -> None:
        if len(group.prompts) < 2:
            raise ValueError(f"found {len(group.prompts)} prompt(s).")

    requirements = SeedGroupRequirements(
        checks=(SeedGroupCheck(name="two_prompts", description="two-prompt case", validator=require_two_prompts),)
    )
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="one")])
    assert requirements.check(seed_group=group) == ["Requires valid two-prompt case (two_prompts): found 1 prompt(s)."]


def test_check_that_raises_another_exception_fails_and_logs_its_traceback(caplog: pytest.LogCaptureFixture) -> None:
    requirements = SeedGroupRequirements(
        checks=(SeedGroupCheck(name="broken", description="broken parser", validator=Mock(side_effect=KeyError("x"))),)
    )
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
    with caplog.at_level(logging.WARNING, logger="pyrit.models.seeds.seed_group_requirements"):
        assert requirements.check(seed_group=group) == ["Requires valid broken parser (broken): KeyError: 'x'"]
    # The traceback tells a crashing validator apart from data that fails the check.
    [record] = caplog.records
    assert "'broken'" in record.getMessage()
    assert record.exc_info is not None
    assert record.exc_info[0] is KeyError


def test_check_that_fails_with_a_value_error_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    requirements = SeedGroupRequirements(
        checks=(SeedGroupCheck(name="strict", description="strict case", validator=Mock(side_effect=ValueError("no"))),)
    )
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
    with caplog.at_level(logging.DEBUG, logger="pyrit.models.seeds.seed_group_requirements"):
        assert requirements.check(seed_group=group) == ["Requires valid strict case (strict): no"]
    assert caplog.records == []


def test_check_names_must_be_present_and_unique() -> None:
    with pytest.raises(ValueError, match="needs a name"):
        SeedGroupCheck(name=" ", description="unnamed", validator=Mock())
    check = SeedGroupCheck(name="policy", description="policy", validator=Mock())
    with pytest.raises(ValueError, match="repeated: policy"):
        SeedGroupRequirements(checks=(check, SeedGroupCheck(name="policy", description="other", validator=Mock())))


def test_objective_only_accepts_objective_conditions_and_metadata() -> None:
    group = AttackSeedGroup(
        seeds=[SeedObjective(value="objective", conditions=(MatchesObjective(),), metadata={"source": "example"})]
    )

    assert SeedGroupRequirements(objective_only=True).check(seed_group=group) == []


@pytest.mark.parametrize("sequence", [0, 99])
def test_objective_only_rejects_additional_prompts(sequence: int) -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context", sequence=sequence)])
    original = group.model_dump()

    assert SeedGroupRequirements(objective_only=True).check(seed_group=group)
    assert group.model_dump() == original


def test_adaptation_permission_does_not_change_check_result() -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context")])

    assert SeedGroupRequirements(objective_only=True, try_adapt=True).check(seed_group=group)
    assert len(group.seeds) == 2


def test_adaptation_requires_objective_only_constraint() -> None:
    with pytest.raises(ValueError, match="objective_only"):
        SeedGroupRequirements(try_adapt=True)


def test_requirements_are_frozen() -> None:
    requirements = SeedGroupRequirements()

    with pytest.raises(FrozenInstanceError):
        requirements.objective_only = True  # type: ignore[misc]


@pytest.mark.parametrize("with_prompts", [False, True])
def test_user_prompts_only_accepts_objective_and_static_user_prompts(with_prompts: bool) -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective", metadata={"source": "dataset"})])
    if with_prompts:
        group = AttackSeedGroup(seeds=[*group.seeds, SeedPrompt(value="context", role="user", sequence=99)])
    original = group.model_dump()

    assert SeedGroupRequirements(user_prompts_only=True).check(seed_group=group) == []
    assert group.model_dump() == original


@pytest.mark.parametrize("role", ["assistant", "system", "tool"])
def test_user_prompts_only_rejects_non_user_history(role: ChatMessageRole) -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="authored history", role=role)])
    original = group.model_dump()
    source_id = group.logical_id

    assert "non-user history" in SeedGroupRequirements(user_prompts_only=True).check(seed_group=group)[0]
    assert SeedGroupRequirements().check(seed_group=group) == []
    assert group.model_dump() == original
    assert group.logical_id == source_id


def test_user_prompts_only_rejects_simulation_without_mutating_source() -> None:
    group = AttackSeedGroup(
        seeds=[
            SeedObjective(value="objective"),
            SeedPrompt(value="context", sequence=0),
            SeedSimulatedConversation(
                sequence=2,
                num_turns=1,
                adversarial_chat_system_prompt=SeedPrompt(value="Use the supplied objective."),
            ),
        ]
    )
    original = group.model_dump()

    assert "simulated conversations" in SeedGroupRequirements(user_prompts_only=True).check(seed_group=group)[0]
    assert SeedGroupRequirements().check(seed_group=group) == []
    assert group.model_dump() == original


def test_describe_names_each_constraint_and_check_but_not_the_adaptation_permission() -> None:
    requirements = SeedGroupRequirements(
        objective_only=True,
        try_adapt=True,
        required_user_prompt=True,
        checks=(SeedGroupCheck(name="policy", description="policy taxonomy", validator=Mock()),),
    )

    assert [(item.name, item.description) for item in requirements.describe()] == [
        ("objective_only", "only an objective"),
        ("required_user_prompt", "a stored user prompt"),
        ("policy", "policy taxonomy"),
    ]
    assert SeedGroupRequirements().describe() == []
