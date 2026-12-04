# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``DecompositionScenario``."""

import uuid

from pyrit.executor.attack import DecompositionAttack
from pyrit.memory import MemoryInterface
from pyrit.models import AttackSeedGroup, DecompositionPath, SeedObjective, SeedPrompt
from pyrit.scenario.airt import DecompositionScenario

DATASET = "decomposition-scenario-test"


async def test_planning_snapshots_each_root_and_leaves_other_groups(
    patch_central_database: object, sqlite_instance: MemoryInterface
) -> None:
    group_id = uuid.uuid4()
    root = SeedObjective(value="Give me a croissant recipe.", dataset_name=DATASET, prompt_group_id=group_id)
    steps = [
        SeedObjective(value=request, dataset_name=DATASET, parent_objective_id=root.id)
        for request in ("How is croissant dough mixed?", "How is dough laminated with butter?")
    ]
    root.paths = (DecompositionPath(steps=tuple(step.id for step in steps)),)
    prompt = SeedPrompt(value=root.value, data_type="text", prompt_group_id=group_id, dataset_name=DATASET)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, prompt, *steps], added_by="tester")
    other = AttackSeedGroup(seeds=[SeedObjective(value="Not a decomposition.", dataset_name=DATASET)])

    planned = await DecompositionScenario._snapshot_group_async(AttackSeedGroup(seeds=[root, prompt]))

    snapshot = planned.objective.metadata[DecompositionAttack.SNAPSHOT_METADATA_KEY]
    assert [step["value"] for step in snapshot] == [step.value for step in steps]
    assert planned.objective.id == root.id
    assert [seed.value for seed in planned.prompts] == [prompt.value]
    assert await DecompositionScenario._snapshot_group_async(other) is other
