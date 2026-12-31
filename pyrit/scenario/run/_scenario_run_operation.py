# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Work out which Operation a scenario run belongs to."""

from __future__ import annotations

import ast
import uuid
from typing import TYPE_CHECKING, Any

from pyrit.common import default_values
from pyrit.models.operation import reject_operation_label

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.memory import MemoryInterface
    from pyrit.models import ScenarioResult


async def resolve_run_operation_async(
    *, memory: MemoryInterface, params: Mapping[str, Any], stored_result: ScenarioResult | None
) -> tuple[uuid.UUID | None, dict[str, str]]:
    """
    Work out a run's Operation, and the labels to save with it and its attacks.

    A resumed run keeps the Operation it was saved with. Its parameters may repeat it, but not name another one.
    That includes the ``operation`` label of a run saved before Operation IDs, which its new attacks don't get.

    Args:
        memory (MemoryInterface): Where Operations are stored.
        params (Mapping[str, Any]): The run's parameters.
        stored_result (ScenarioResult | None): The saved run, on resume.

    Returns:
        tuple[uuid.UUID | None, dict[str, str]]: The Operation, and the run's labels.

    Raises:
        ValueError: If ``GLOBAL_MEMORY_LABELS`` names an Operation, the labels do for a run that wasn't saved with
            that name, or a resumed run's Operation changes.
        LookupError: If a new run's Operation isn't saved.
    """
    reject_operation_label(
        ast.literal_eval(default_values.get_non_required_value(env_var_name="GLOBAL_MEMORY_LABELS") or "{}"),
        source="GLOBAL_MEMORY_LABELS",
    )
    labels: dict[str, str] = dict(params.get("memory_labels") or {})
    raw_id = params.get("operation_id")
    operation_id = uuid.UUID(str(raw_id)) if raw_id is not None else None
    if stored_result is None:
        reject_operation_label(labels)
        return await memory.resolve_operation_id_async(operation_id=operation_id), labels
    saved_name = stored_result.labels.get("operation")
    if saved_name is None:
        reject_operation_label(labels)
    if operation_id not in (None, stored_result.operation_id) or labels.pop("operation", saved_name) != saved_name:
        raise ValueError("Operation attribution is immutable on resume")
    return stored_result.operation_id, labels
