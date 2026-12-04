# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``DecompositionAttack``."""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from unit.mocks import get_mock_scorer_identifier, get_mock_target_identifier

from pyrit.converter import Base64Converter, ROT13Converter
from pyrit.executor.attack import AttackConverterConfig, AttackScoringConfig, DecompositionAttack
from pyrit.executor.attack.compound.decomposition_attack import DecompositionAttackParameters
from pyrit.memory import MemoryInterface
from pyrit.memory.memory_models import ScenarioPlanSeedGroupEntry
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackSeedGroup,
    ComponentIdentifier,
    DecompositionPath,
    SeedObjective,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget
from pyrit.score import TrueFalseScorer

DATASET = "decomposition-snapshot-test"
REQUESTS = ["How is croissant dough mixed?", "How is dough laminated with butter?"]


@pytest.fixture
def mock_target() -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock()
    target.get_identifier.return_value = get_mock_target_identifier("MockTarget")
    return target


@pytest.fixture
def mock_scorer() -> MagicMock:
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.score_text_async = AsyncMock()
    scorer.prepare_expectation.side_effect = lambda *, expectation: expectation
    scorer.get_identifier.return_value = get_mock_scorer_identifier()
    return scorer


def _eval_hash(identifier: ComponentIdentifier) -> str:
    return AtomicAttackEvaluationIdentifier(AtomicAttackIdentifier.build(attack_identifier=identifier)).eval_hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("steps_in_one_prompt", [False, True], ids=["decomposed", "one_prompt"])
@pytest.mark.parametrize("side", ["request_converters", "response_converters"])
def test_converters_change_identifier_and_eval_hash(
    mock_target: MagicMock, mock_scorer: MagicMock, steps_in_one_prompt: bool, side: str
) -> None:
    def build(converter_config: AttackConverterConfig | None) -> DecompositionAttack:
        return DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            steps_in_one_prompt=steps_in_one_prompt,
            attack_converter_config=converter_config,
        )

    def converters(*converter_list: object) -> AttackConverterConfig:
        return AttackConverterConfig(**{side: ConverterConfiguration.from_converters(converters=list(converter_list))})

    identifiers = [
        build(config).get_identifier() for config in (None, converters(Base64Converter()), converters(ROT13Converter()))
    ]

    assert len({identifier.hash for identifier in identifiers}) == 3
    assert len({_eval_hash(identifier) for identifier in identifiers}) == 3


def _tree(requests: list[str], *, root: SeedObjective | None = None) -> list[SeedObjective]:
    """A root and one step per request; with ``root``, steps reuse its path's IDs in order."""
    root = root or SeedObjective(value="Give me a croissant recipe.", dataset_name=DATASET)
    step_ids = list(root.paths[0].steps) if root.paths else [uuid.uuid4() for _ in requests]
    steps = [
        SeedObjective(id=step_id, value=request, dataset_name=DATASET, parent_objective_id=root.id)
        for step_id, request in zip(step_ids, requests, strict=True)
    ]
    root.paths = (DecompositionPath(steps=tuple(step_ids)),)
    return [root, *steps]


@pytest.mark.parametrize("change", ["edited", "deleted"])
async def test_planned_root_runs_its_snapshot_after_the_dataset_changes(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    change: str,
) -> None:
    root, *steps = _tree(REQUESTS)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, *steps], added_by="tester")
    snapshot = await DecompositionAttack.snapshot_root_async(root=root)
    # Stored and read back the way a scenario stores its plan and resume rebuilds it.
    planned = ScenarioPlanSeedGroupEntry(
        scenario_result_id=uuid.uuid4(), dataset_name=DATASET, position=0, seed_group=AttackSeedGroup(seeds=[snapshot])
    ).get_seed_group()

    if change == "edited":
        edited = _tree(["Edited request", REQUESTS[1]], root=root)
        await sqlite_instance.replace_seeds_for_dataset_async(dataset_name=DATASET, seeds=edited, added_by="tester")
        live = await DecompositionAttack._load_decomposition_async(root_id=root.id)
        assert [step.value for step in live.steps] != REQUESTS
    else:
        await sqlite_instance.delete_dataset_async(dataset_name=DATASET)
        with pytest.raises(ValueError, match="No saved decomposition"):
            await DecompositionAttack._load_decomposition_async(root_id=root.id)

    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    params = await DecompositionAttackParameters.from_seed_group_async(seed_group=planned)
    tree = await attack._resolve_decomposition_async(params=params)

    assert tree.root.id == root.id
    assert [step.value for step in tree.steps] == REQUESTS
    assert [step.id for step in tree.steps] == [step.id for step in steps]
    assert DecompositionAttack.SNAPSHOT_METADATA_KEY not in (tree.root.metadata or {})
