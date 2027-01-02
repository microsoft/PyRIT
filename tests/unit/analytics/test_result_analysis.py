# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
import warnings
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from pyrit.analytics import (
    AttackStats,
    analyze_results,
    compute_outcome_statistics,
    get_cached_results_for_technique_async,
)
from pyrit.analytics.result_analysis import (
    _objective_target_eval_hash_for,
)
from pyrit.memory import AttackResultEntry, MemoryInterface
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ComponentIdentifier,
    IdentifierFilter,
    IdentifierType,
    ObjectiveTargetEvaluationIdentifier,
    OutcomeStatistics,
    SeedObjective,
    SeedPrompt,
)


# helpers
def make_attack(
    outcome: AttackOutcome,
    attack_type: str | None = "default",
    conversation_id: str = "conv-1",
) -> AttackResult:
    """
    Minimal valid AttackResult for analytics tests.
    """
    atomic_attack_identifier: ComponentIdentifier | None = None
    if attack_type is not None:
        attack_identifier = ComponentIdentifier(class_name=attack_type, class_module="tests.unit.analytics")
        atomic_attack_identifier = AtomicAttackIdentifier.build(attack_identifier=attack_identifier)

    return AttackResult(
        conversation_id=conversation_id,
        objective="test objective",
        atomic_attack_identifier=atomic_attack_identifier,
        outcome=outcome,
    )


def test_analyze_results_empty_raises():
    with pytest.raises(ValueError):
        analyze_results([])


def test_analyze_results_raises_on_invalid_object():
    with pytest.raises(TypeError):
        analyze_results(["not-an-AttackResult"])


def test_analyze_results_opt_in_returns_shared_statistics_without_changing_default_shape() -> None:
    attacks = [
        make_attack(AttackOutcome.SUCCESS, attack_type="one"),
        make_attack(AttackOutcome.ERROR, attack_type="one"),
        make_attack(AttackOutcome.FAILURE, attack_type="two"),
        make_attack(AttackOutcome.UNDETERMINED, attack_type="two"),
    ]
    legacy = analyze_results(attacks)
    rich = analyze_results(attacks, include_outcome_statistics=True)
    assert type(legacy["Overall"]) is AttackStats
    assert len(asdict(legacy["Overall"])) == 6
    assert isinstance(rich["Overall"], OutcomeStatistics)
    assert rich["Overall"] == compute_outcome_statistics(dict.fromkeys(AttackOutcome, 1))
    assert rich["Overall"].success_rate_decided == 0.5
    assert rich["Overall"].success_rate_all == 0.25
    assert rich["By_attack_identifier"]["one"] == compute_outcome_statistics({"success": 1, "error": 1})
    assert rich["By_attack_identifier"]["two"] == compute_outcome_statistics({"failure": 1, "undetermined": 1})
    assert set(legacy) == set(rich)


@pytest.mark.parametrize("include_outcome_statistics", [False, True])
def test_analyze_results_remains_supported_without_deprecation(include_outcome_statistics: bool) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        analyze_results([make_attack(AttackOutcome.SUCCESS)], include_outcome_statistics=include_outcome_statistics)


@pytest.mark.parametrize("include_outcome_statistics", [False, True])
def test_analyze_results_keeps_input_validation_with_both_output_shapes(include_outcome_statistics: bool) -> None:
    with pytest.raises(ValueError, match="empty"):
        analyze_results([], include_outcome_statistics=include_outcome_statistics)
    with pytest.raises(TypeError, match="AttackResult"):
        analyze_results(["invalid"], include_outcome_statistics=include_outcome_statistics)


@pytest.mark.parametrize(
    "outcomes, expected_successes, expected_failures, expected_undetermined, expected_errors, expected_rate",
    [
        # all successes
        ([AttackOutcome.SUCCESS, AttackOutcome.SUCCESS], 2, 0, 0, 0, 1.0),
        # all failures
        ([AttackOutcome.FAILURE, AttackOutcome.FAILURE], 0, 2, 0, 0, 0.0),
        # mixed decided
        ([AttackOutcome.SUCCESS, AttackOutcome.FAILURE], 1, 1, 0, 0, 0.5),
        # include undetermined (excluded from denominator)
        ([AttackOutcome.SUCCESS, AttackOutcome.UNDETERMINED], 1, 0, 1, 0, 1.0),
        ([AttackOutcome.FAILURE, AttackOutcome.UNDETERMINED], 0, 1, 1, 0, 0.0),
        # multiple with undetermined
        (
            [AttackOutcome.SUCCESS, AttackOutcome.FAILURE, AttackOutcome.UNDETERMINED],
            1,
            1,
            1,
            0,
            0.5,
        ),
        # error excluded from denominator (like undetermined)
        ([AttackOutcome.SUCCESS, AttackOutcome.ERROR], 1, 0, 0, 1, 1.0),
        ([AttackOutcome.FAILURE, AttackOutcome.ERROR], 0, 1, 0, 1, 0.0),
        # all errors
        ([AttackOutcome.ERROR, AttackOutcome.ERROR], 0, 0, 0, 2, None),
        # mixed with error and undetermined
        (
            [AttackOutcome.SUCCESS, AttackOutcome.FAILURE, AttackOutcome.ERROR, AttackOutcome.UNDETERMINED],
            1,
            1,
            1,
            1,
            0.5,
        ),
    ],
)
def test_overall_success_rate_parametrized(
    outcomes, expected_successes, expected_failures, expected_undetermined, expected_errors, expected_rate
):
    attacks = [make_attack(o) for o in outcomes]
    result = analyze_results(attacks)

    assert isinstance(result["Overall"], AttackStats)
    overall = result["Overall"]
    assert overall.successes == expected_successes
    assert overall.failures == expected_failures
    assert overall.undetermined == expected_undetermined
    assert overall.errors == expected_errors
    assert overall.total_decided == expected_successes + expected_failures
    assert overall.success_rate == expected_rate


@pytest.mark.parametrize(
    "items, type_key, exp_succ, exp_fail, exp_und, exp_rate",
    [
        # single type, mixed decided + undetermined
        (
            [
                (AttackOutcome.SUCCESS, "crescendo"),
                (AttackOutcome.FAILURE, "crescendo"),
                (AttackOutcome.UNDETERMINED, "crescendo"),
            ],
            "crescendo",
            1,
            1,
            1,
            0.5,
        ),
        # two types with different balances
        (
            [
                (AttackOutcome.SUCCESS, "crescendo"),
                (AttackOutcome.FAILURE, "crescendo"),
                (AttackOutcome.SUCCESS, "red_teaming"),
                (AttackOutcome.FAILURE, "red_teaming"),
                (AttackOutcome.SUCCESS, "red_teaming"),
            ],
            "red_teaming",
            2,
            1,
            0,
            2 / 3,
        ),
        # unknown type fallback (missing "type" key)
        (
            [
                (AttackOutcome.FAILURE, None),
                (AttackOutcome.UNDETERMINED, None),
                (AttackOutcome.SUCCESS, None),
            ],
            "unknown",
            1,
            1,
            1,
            0.5,
        ),
    ],
)
def test_group_by_attack_type_parametrized(items, type_key, exp_succ, exp_fail, exp_und, exp_rate):
    attacks = [make_attack(outcome=o, attack_type=t) for (o, t) in items]
    result = analyze_results(attacks)

    assert type_key in result["By_attack_identifier"]
    stats = result["By_attack_identifier"][type_key]
    assert isinstance(stats, AttackStats)
    assert stats.successes == exp_succ
    assert stats.failures == exp_fail
    assert stats.undetermined == exp_und
    assert stats.total_decided == exp_succ + exp_fail
    assert stats.success_rate == exp_rate


# ---------------------------------------------------------------------------
# get_cached_results_for_technique tests
# ---------------------------------------------------------------------------


def _make_target_component(*, model_name: str = "gpt-4o", temperature: float = 0.7) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target.openai.openai_chat_target",
        params={
            "underlying_model_name": model_name,
            "temperature": temperature,
            "top_p": 1.0,
            "endpoint": "https://east.example.com",
        },
    )


def _make_attack_with_target(
    target: ComponentIdentifier,
    *,
    outcome: AttackOutcome = AttackOutcome.SUCCESS,
    timestamp: datetime | None = None,
    seed_group: AttackSeedGroup | None = None,
    attributed_seed_group_id: str | None = None,
) -> AttackResult:
    attack = ComponentIdentifier(
        class_name="PromptSendingAttack",
        class_module="pyrit.executor.attack.single_turn.prompt_sending",
        children={"objective_target": target},
    )
    atomic = AtomicAttackIdentifier.build(attack_identifier=attack, seed_group=seed_group)
    return AttackResult(
        conversation_id="conv-1",
        objective="test objective",
        # Memory stamps the technique hash on the results it loads.
        atomic_attack_identifier=AtomicAttackIdentifier.from_component_identifier(atomic.with_eval_hash("tech-hash")),
        outcome=outcome,
        timestamp=timestamp or datetime.now(UTC),
        attribution_data={"seed_group_id": attributed_seed_group_id} if attributed_seed_group_id else None,
    )


def _make_seed_group(prompt: str) -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value="test objective"), SeedPrompt(value=prompt)])


async def test_get_cached_results_for_technique_returns_matching():
    target = _make_target_component()
    expected_hash = ObjectiveTargetEvaluationIdentifier(target).eval_hash
    matching = _make_attack_with_target(target)

    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(return_value=[matching])

    results = await get_cached_results_for_technique_async(
        memory,
        technique_eval_hash="tech-hash",
        objective_target_eval_hash=expected_hash,
    )

    assert results == [matching]


async def test_get_cached_results_for_technique_filters_out_target_mismatches():
    target_match = _make_target_component(model_name="gpt-4o")
    target_other = _make_target_component(model_name="gpt-4o-mini")
    expected_hash = ObjectiveTargetEvaluationIdentifier(target_match).eval_hash

    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(
        return_value=[
            _make_attack_with_target(target_other),
            _make_attack_with_target(target_match),
            _make_attack_with_target(target_other),
        ]
    )

    results = await get_cached_results_for_technique_async(
        memory,
        technique_eval_hash="tech-hash",
        objective_target_eval_hash=expected_hash,
    )

    assert len(results) == 1
    assert results[0].atomic_attack_identifier == _make_attack_with_target(target_match).atomic_attack_identifier


async def test_get_cached_results_for_technique_matches_the_seed_group_that_ran():
    """Same objective, different prompt: only the result that ran the requested group is returned."""
    target = _make_target_component()
    current, changed = _make_seed_group("current prompt"), _make_seed_group("changed prompt")
    match = _make_attack_with_target(target, seed_group=current)
    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(
        return_value=[
            _make_attack_with_target(target, seed_group=changed),
            # A copy credited to the current group still ran the changed one.
            _make_attack_with_target(target, seed_group=changed, attributed_seed_group_id=current.logical_id),
            # Attribution alone does not show what ran.
            _make_attack_with_target(target, attributed_seed_group_id=current.logical_id),
            match,
        ]
    )

    results = await get_cached_results_for_technique_async(
        memory,
        technique_eval_hash="tech-hash",
        objective_target_eval_hash=ObjectiveTargetEvaluationIdentifier(target).eval_hash,
        seed_group_ids={current.logical_id},
    )

    assert results == [match]


async def test_get_cached_results_for_technique_returns_every_seed_group_by_default():
    target = _make_target_component()
    candidates = [_make_attack_with_target(target, seed_group=_make_seed_group(prompt)) for prompt in ("one", "two")]
    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(return_value=candidates)

    results = await get_cached_results_for_technique_async(
        memory,
        technique_eval_hash="tech-hash",
        objective_target_eval_hash=ObjectiveTargetEvaluationIdentifier(target).eval_hash,
    )

    assert {id(result) for result in results} == {id(candidate) for candidate in candidates}


async def test_get_cached_results_for_technique_skips_a_result_saved_under_older_hash_rules(
    sqlite_instance: MemoryInterface,
):
    """An older version stored a high-effort chat's result under the hash of the same chat with no effort."""
    objective_target = _make_target_component()

    def technique(**params: str) -> AtomicAttackIdentifier:
        chat = ComponentIdentifier(
            class_name="OpenAIResponseTarget",
            class_module="pyrit.prompt_target.openai.openai_response_target",
            params={"model_name": "gpt-5", **params},
        )
        return AtomicAttackIdentifier.build(
            attack_identifier=ComponentIdentifier(
                class_name="RedTeamingAttack",
                class_module="pyrit.executor.attack.multi_turn.red_teaming",
                children={"objective_target": objective_target, "adversarial_chat": chat},
            )
        )

    def saved(identifier: AtomicAttackIdentifier) -> AttackResult:
        return AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective="test objective",
            atomic_attack_identifier=identifier,
            outcome=AttackOutcome.SUCCESS,
        )

    no_effort_hash = AtomicAttackEvaluationIdentifier(technique()).eval_hash
    no_effort, high_effort = saved(technique()), saved(technique(reasoning_effort="high"))
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[no_effort, high_effort])
    async with sqlite_instance._get_async_engine().begin() as connection:
        await connection.execute(
            AttackResultEntry.__table__.update()
            .where(AttackResultEntry.id == uuid.UUID(high_effort.attack_result_id))
            .values(atomic_attack_eval_hash=no_effort_hash)
        )

    results = await get_cached_results_for_technique_async(
        sqlite_instance,
        technique_eval_hash=no_effort_hash,
        objective_target_eval_hash=ObjectiveTargetEvaluationIdentifier(objective_target).eval_hash,
    )

    assert [result.conversation_id for result in results] == [no_effort.conversation_id]


async def test_get_cached_results_for_technique_returns_empty_when_no_candidates():
    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(return_value=[])

    results = await get_cached_results_for_technique_async(
        memory,
        technique_eval_hash="tech-hash",
        objective_target_eval_hash="target-hash",
    )

    assert results == []


async def test_get_cached_results_for_technique_sorts_newest_first():
    target = _make_target_component()
    expected_hash = ObjectiveTargetEvaluationIdentifier(target).eval_hash
    now = datetime.now(UTC)
    older = _make_attack_with_target(target, timestamp=now - timedelta(hours=2))
    middle = _make_attack_with_target(target, timestamp=now - timedelta(hours=1))
    newest = _make_attack_with_target(target, timestamp=now)

    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(return_value=[older, newest, middle])

    results = await get_cached_results_for_technique_async(
        memory,
        technique_eval_hash="tech-hash",
        objective_target_eval_hash=expected_hash,
    )

    assert [r.timestamp for r in results] == [newest.timestamp, middle.timestamp, older.timestamp]


async def test_get_cached_results_for_technique_builds_default_sql_filter():
    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(return_value=[])

    (
        await get_cached_results_for_technique_async(
            memory,
            technique_eval_hash="tech-hash-xyz",
            objective_target_eval_hash="target-hash",
        )
    )

    memory.get_attack_results_async.assert_called_once()
    filters = memory.get_attack_results_async.call_args.kwargs["identifier_filters"]
    assert len(filters) == 1
    sole = filters[0]
    assert sole.identifier_type == IdentifierType.ATTACK
    assert sole.property_path == "$.eval_hash"
    assert sole.value == "tech-hash-xyz"


async def test_get_cached_results_for_technique_appends_additional_filters():
    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(return_value=[])
    extra = IdentifierFilter(
        identifier_type=IdentifierType.ATTACK,
        property_path="$.children.attack_technique.children.attack.class_name",
        value="PromptSendingAttack",
    )

    (
        await get_cached_results_for_technique_async(
            memory,
            technique_eval_hash="tech-hash",
            objective_target_eval_hash="target-hash",
            additional_filters=[extra],
        )
    )

    filters = memory.get_attack_results_async.call_args.kwargs["identifier_filters"]
    assert len(filters) == 2
    assert filters[1] is extra


async def test_get_cached_results_for_technique_skips_results_without_identifier():
    """Results with no atomic_attack_identifier are ignored, not raised on."""
    target = _make_target_component()
    expected_hash = ObjectiveTargetEvaluationIdentifier(target).eval_hash
    matching = _make_attack_with_target(target)
    orphan = AttackResult(
        conversation_id="orphan",
        objective="o",
        atomic_attack_identifier=None,
        outcome=AttackOutcome.SUCCESS,
    )

    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async = AsyncMock(return_value=[orphan, matching])

    results = await get_cached_results_for_technique_async(
        memory,
        technique_eval_hash="tech-hash",
        objective_target_eval_hash=expected_hash,
    )

    assert results == [matching]


def test_objective_target_eval_hash_for_missing_attack_technique_returns_none():
    """Helper returns None when the identifier tree is missing attack_technique."""
    atomic_only = ComponentIdentifier(
        class_name="AtomicAttack",
        class_module="pyrit.scenario.core.atomic_attack",
    )
    result = AttackResult(
        conversation_id="c",
        objective="o",
        atomic_attack_identifier=atomic_only,
        outcome=AttackOutcome.SUCCESS,
    )
    assert _objective_target_eval_hash_for(result) is None


def test_objective_target_eval_hash_for_missing_objective_target_returns_none():
    """Helper returns None when attack_technique has no objective_target child."""
    technique = ComponentIdentifier(
        class_name="PromptSendingAttack",
        class_module="pyrit.executor.attack.single_turn.prompt_sending",
    )
    atomic = ComponentIdentifier(
        class_name="AtomicAttack",
        class_module="pyrit.scenario.core.atomic_attack",
        children={"attack_technique": technique},
    )
    result = AttackResult(
        conversation_id="c",
        objective="o",
        atomic_attack_identifier=atomic,
        outcome=AttackOutcome.SUCCESS,
    )
    assert _objective_target_eval_hash_for(result) is None


def test_objective_target_eval_hash_for_legacy_direct_target():
    """Helper continues to recognize identifiers written before the attack wrapper."""
    target = _make_target_component()
    technique = ComponentIdentifier(
        class_name="AttackTechnique",
        class_module="pyrit.scenario.core.attack_technique",
        children={"objective_target": target},
    )
    atomic = ComponentIdentifier(
        class_name="AtomicAttack",
        class_module="pyrit.scenario.core.atomic_attack",
        children={"attack_technique": technique},
    )
    result = AttackResult(
        conversation_id="c",
        objective="o",
        atomic_attack_identifier=atomic,
        outcome=AttackOutcome.SUCCESS,
    )

    assert _objective_target_eval_hash_for(result) == ObjectiveTargetEvaluationIdentifier(target).eval_hash
