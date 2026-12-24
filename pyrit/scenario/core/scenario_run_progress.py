# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a run already has results for: reused ones, finished ones, and what is left to do."""

from __future__ import annotations

import logging
import uuid
from collections import Counter
from typing import TYPE_CHECKING, Any

from pyrit.common.utils import to_sha256
from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.models import AttackResultMetadata, AttackResultSelection

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import AttackResult
    from pyrit.scenario.core.atomic_attack import AtomicAttack

logger = logging.getLogger(__name__)


async def save_cached_results_async(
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
                        "labels": {key: value for key, value in labels.items() if key != "operation"},
                        "metadata": metadata,
                    },
                )
            )
    if copies:
        await memory.add_attack_results_to_memory_async(attack_results=copies)
    for attack in atomic_attacks:
        attack.cached_results = {}


async def get_unfinished_attacks_async(
    *, memory: MemoryInterface, scenario_result_id: str, atomic_attacks: Sequence[AtomicAttack]
) -> list[AtomicAttack]:
    """
    Get the list of atomic attacks that still have objectives to complete.

    Uses ``objective_sha256`` as the stable identity for resume: each
    atomic attack enforces uniqueness of objective hashes at construction
    time, and the executor stamps ``attribution_parent_id`` +
    ``attribution_data["parent_collection"]`` on the row so a content-hash
    join is sufficient. Each call reads a fresh snapshot before filtering any
    seed groups; a read failure propagates to the scenario's retry policy.

    Returns:
        list[AtomicAttack]: List of atomic attacks with uncompleted objectives.
    """
    remaining_attacks: list[AtomicAttack] = []
    # Read and index one snapshot before changing any attack's remaining work.
    completed_by_attack, failed_attack_keys = await _get_attack_progress_async(
        memory=memory, scenario_result_id=scenario_result_id
    )

    for atomic_attack in atomic_attacks:
        name = atomic_attack.atomic_attack_name
        completed_hashes = completed_by_attack.get((name, atomic_attack.technique_eval_hash), set()) | (
            completed_by_attack.get((name, None), set())
        )

        if completed_hashes:
            original_count = len(atomic_attack.seed_groups)
            atomic_attack.drop_seed_groups_with_hashes(hashes=completed_hashes)
            remaining_count = len(atomic_attack.seed_groups)
            if remaining_count == 0:
                logger.info(
                    f"Atomic attack '{atomic_attack.atomic_attack_name}' has all objectives completed, skipping"
                )
                continue
            if remaining_count < original_count:
                logger.info(
                    f"Atomic attack '{atomic_attack.atomic_attack_name}' has "
                    f"{remaining_count}/{original_count} objectives remaining"
                )

        remaining_attacks.append(atomic_attack)

    # Order attacks without a pending failure first, then failed attacks by their
    # latest pending failure, oldest first. The sort is stable within each group.
    # A legacy failure row with no eval hash matches name-only. Only trust that fallback when
    # the name is unique among all atomic attacks; with two attacks sharing a name but using
    # different techniques, a legacy row for one must not demote both. Counting over all
    # attacks also keeps the name ambiguous after one namesake completes.
    attack_name_counts = Counter(attack.atomic_attack_name for attack in atomic_attacks)

    def failure_rank(attack: AtomicAttack) -> tuple[bool, float]:
        attack_key = (attack.atomic_attack_name, attack.technique_eval_hash)
        timestamp = failed_attack_keys.get(attack_key)
        if timestamp is None and attack_name_counts[attack.atomic_attack_name] == 1:
            timestamp = failed_attack_keys.get((attack.atomic_attack_name, None))
        return timestamp is not None, timestamp or 0.0

    remaining_attacks.sort(key=failure_rank)
    return remaining_attacks


async def _get_attack_progress_async(
    *, memory: MemoryInterface, scenario_result_id: str
) -> tuple[dict[tuple[str, str | None], set[str]], dict[tuple[str, str | None], float]]:
    """
    Read completed objectives and failed attacks from one result snapshot.

    Completed objectives are content-addressed by ``to_sha256(objective)``
    and keyed by ``(parent_collection, parent_eval_hash)`` so two atomic
    attacks sharing a name but using different techniques never
    cross-pollinate their progress on resume. Rows persisted before
    ``parent_eval_hash`` existed match name-only as a backward-compatible
    fallback.

    ``ERROR`` rows and rows carrying an ``AttackPreparationFailure`` are not
    completed, but they mark the attack as failed. A failed attack's rank is
    the timestamp of its latest still-pending failure: retries put the
    earliest one first so a permanently failing attack cannot starve the
    other failed attacks forever.

    Returns:
        tuple: Completed objective hashes and the latest still-pending
            failure timestamp per attack key. A missing eval hash is
            represented as ``None`` in both.

    Raises:
        Exception: If persisted progress cannot be read. Treating a failed
            read as empty progress would re-execute already-completed
            objectives.
    """
    rows = await memory.get_attack_results_async(
        scenario_result_id=scenario_result_id, result_selection=AttackResultSelection.ALL_RESULTS
    )
    completed_by_attack: dict[tuple[str, str | None], set[str]] = {}
    failure_rows: list[tuple[tuple[str, str | None], str | None, float]] = []
    for row in rows:
        attribution = row.attribution_data
        name: Any = None
        eval_hash: Any = None
        if isinstance(attribution, dict):
            name = attribution.get("parent_collection")
            eval_hash = attribution.get("parent_eval_hash")
            # A persisted child row from a compound attack (e.g. FIRST_SUCCESS) carries its
            # parent's linkage but its own ERROR only reflects that one attempt, not the
            # parent. Only a top-level row (no attempt_index) can demote the parent attack.
            if (
                not is_measured_result(result=row)
                and isinstance(name, str)
                and (eval_hash is None or isinstance(eval_hash, str))
                and AttackResultMetadata.from_metadata(metadata=attribution).attempt_index is None
            ):
                timestamp = row.timestamp.timestamp()
                objective_hash = to_sha256(row.objective) if row.objective else None
                failure_rows.append(((name, eval_hash), objective_hash, timestamp))

        # ERROR rows and preparation failures stay pending. Every other row did reach the
        # target and recorded the best verdict available -- including UNDETERMINED when no
        # scorer was configured or the scorer abstained. Those are measured results of a
        # deterministic configuration; retrying them would re-send the objective on every
        # resume without ever converging.
        if not is_measured_result(result=row) or not attribution or not row.objective:
            continue
        if AttackResultMetadata.from_metadata(metadata=attribution).attempt_index is not None:
            continue
        if not isinstance(name, str) or (eval_hash is not None and not isinstance(eval_hash, str)):
            continue
        completed_by_attack.setdefault((name, eval_hash), set()).add(to_sha256(row.objective))

    failed_attack_keys: dict[tuple[str, str | None], float] = {}
    for attack_key, objective_hash, timestamp in failure_rows:
        if objective_hash is not None and objective_hash in completed_by_attack.get(attack_key, set()):
            continue
        failed_attack_keys[attack_key] = max(failed_attack_keys.get(attack_key, 0.0), timestamp)
    return completed_by_attack, failed_attack_keys
