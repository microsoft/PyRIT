# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a run already has results for: reused ones, finished ones, and what is left to do."""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from typing import TYPE_CHECKING

from pyrit.common.utils import to_sha256
from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.models import AttackResultMetadata, AttackResultSelection

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import AttackResult
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack

logger = logging.getLogger(__name__)


async def copy_cached_results_async(
    *,
    memory: MemoryInterface,
    scenario_result_id: str,
    operation_id: uuid.UUID | None,
    memory_labels: Mapping[str, str],
    atomic_attacks: Sequence[AtomicAttack],
) -> None:
    """
    Copy the earlier results that attacks reuse into this run, so it counts them as done.

    The copies get new IDs and are attributed to this run. The originals stay with theirs.

    Args:
        memory (MemoryInterface): Where to save them.
        scenario_result_id (str): This run.
        operation_id (uuid.UUID | None): The operation this run belongs to.
        memory_labels (Mapping[str, str]): This run's labels, which win over the original's.
        atomic_attacks (Sequence[AtomicAttack]): The run's attacks. Each is left without cached results.
    """
    copies: list[AttackResult] = []
    for attack in atomic_attacks:
        for seed_group_id, result in attack.cached_results.items():
            labels = {**result.labels, **memory_labels}
            operator = labels.pop("operator", result.operator)
            metadata = dict(result.metadata)
            metadata.setdefault("cached_from_attack_result_id", result.attack_result_id)
            copies.append(
                result.model_copy(
                    deep=True,
                    update={
                        "attack_result_id": str(uuid.uuid4()),
                        "attribution_parent_id": scenario_result_id,
                        # The copy belongs to the planned unit it answers, whatever the original was attributed to.
                        "attribution_data": {
                            **(result.attribution_data or {}),
                            "parent_collection": attack.atomic_attack_name,
                            "seed_group_id": seed_group_id,
                            "parent_eval_hash": attack.technique_eval_hash,
                        },
                        "operation_id": operation_id,
                        "operation": None,
                        "operator": operator,
                        "labels": labels,
                        "metadata": metadata,
                    },
                )
            )
    if copies:
        await memory.add_attack_results_to_memory_async(attack_results=copies)
    for attack in atomic_attacks:
        attack.cached_results = {}


async def drop_finished_objectives_async(
    *, memory: MemoryInterface, scenario_result_id: str, atomic_attacks: Sequence[AtomicAttack]
) -> list[AtomicAttack]:
    """
    Return the attacks that still have objectives to run, each left with only those.

    Attacks that failed go last, starting with the one that failed longest ago, so an attack that always fails can't
    keep the others from running.

    Args:
        memory (MemoryInterface): Where the run's results are.
        scenario_result_id (str): The run.
        atomic_attacks (Sequence[AtomicAttack]): The run's attacks.

    Returns:
        list[AtomicAttack]: The unfinished attacks, in the order to run them.
    """
    completed, failed_at = await _read_progress_async(memory=memory, scenario_result_id=scenario_result_id)
    unfinished: list[AtomicAttack] = []
    for attack in atomic_attacks:
        count = len(attack.seed_groups)
        attack.drop_seed_groups_with_hashes(hashes=completed[_get_key(attack)])
        remaining = len(attack.seed_groups)
        if remaining < count:
            logger.info(f"Atomic attack '{attack.atomic_attack_name}' has {remaining}/{count} objectives remaining")
        if remaining:
            unfinished.append(attack)
    return sorted(unfinished, key=lambda attack: failed_at.get(_get_key(attack), 0.0))


def _get_key(attack: AtomicAttack) -> tuple[str, str]:
    # Two attacks can share a name and use different techniques.
    return attack.atomic_attack_name, attack.technique_eval_hash


async def _read_progress_async(
    *, memory: MemoryInterface, scenario_result_id: str
) -> tuple[defaultdict[tuple[str, str], set[str]], dict[tuple[str, str], float]]:
    rows = await memory.get_attack_results_async(
        scenario_result_id=scenario_result_id, result_selection=AttackResultSelection.ALL_RESULTS
    )
    completed: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    failures: list[tuple[tuple[str, str], str, float]] = []
    for row in rows:
        attribution = row.attribution_data or {}
        # An attempt inside a compound attack says nothing about the attack as a whole, which has its own result.
        if AttackResultMetadata.from_metadata(metadata=attribution).attempt_index is not None:
            continue
        key = (str(attribution.get("parent_collection")), str(attribution.get("parent_eval_hash")))
        objective_hash = to_sha256(row.objective)
        # An undetermined result is complete too: sending the objective again would end the same way.
        if is_measured_result(result=row):
            completed[key].add(objective_hash)
        else:
            failures.append((key, objective_hash, row.timestamp.timestamp()))
    failed_at: dict[tuple[str, str], float] = {}
    for key, objective_hash, timestamp in failures:
        if objective_hash not in completed[key]:
            failed_at[key] = max(failed_at.get(key, 0.0), timestamp)
    return completed, failed_at
