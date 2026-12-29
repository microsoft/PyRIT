# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Work out which Operation a scenario run belongs to."""

from __future__ import annotations

import ast
import uuid
from typing import TYPE_CHECKING, Any

from pyrit.common import default_values

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.memory import MemoryInterface
    from pyrit.models import ScenarioResult


async def resolve_run_operation_async(
    *, memory: MemoryInterface, params: Mapping[str, Any], stored_result: ScenarioResult | None
) -> tuple[uuid.UUID | None, dict[str, str]]:
    """
    Work out a run's Operation, and the labels to save with it and its attacks.

    A resumed run keeps the Operation it was saved with. Its parameters may name it again, but not another one.

    Args:
        memory (MemoryInterface): Where Operations are stored.
        params (Mapping[str, Any]): The run's parameters.
        stored_result (ScenarioResult | None): The saved run, on resume.

    Returns:
        tuple[uuid.UUID | None, dict[str, str]]: The Operation, and the run's labels.
    """
    labels: dict[str, str] = dict(params.get("memory_labels") or {})
    name = labels.pop("operation", None)
    raw_id = params.get("operation_id")
    operation_id = uuid.UUID(str(raw_id)) if raw_id is not None else None
    if stored_result is not None:
        await _require_same_operation_async(
            memory=memory, operation_id=operation_id, name=name, stored_result=stored_result
        )
        operation_id, name = stored_result.operation_id, stored_result.labels.get("operation")
    elif operation_id is not None:
        operation_id = await memory.resolve_operation_id_async(operation_id=operation_id, operation_name=name)
        name = None
    else:
        name = name or _get_default_operation_name()
        operation_id = await memory.resolve_operation_id_async(operation_id=None, operation_name=name)
    # TODO(PyRIT 1.4): Remove with Operation name attribution, which keeps the name on the run and its attacks.
    if name is not None:
        labels["operation"] = name
    return operation_id, labels


async def _require_same_operation_async(
    *, memory: MemoryInterface, operation_id: uuid.UUID | None, name: str | None, stored_result: ScenarioResult
) -> None:
    requested: list[uuid.UUID | None] = [operation_id] if operation_id is not None else []
    if name is not None and name != stored_result.labels.get("operation"):
        requested.append(await memory.resolve_operation_id_async(operation_id=None, operation_name=name))
    if any(one is None or one != stored_result.operation_id for one in requested):
        raise ValueError("Operation attribution is immutable on resume")


def _get_default_operation_name() -> str | None:
    labels = ast.literal_eval(default_values.get_non_required_value(env_var_name="GLOBAL_MEMORY_LABELS") or "{}")
    name = labels.get("operation")
    return str(name) if name is not None else None
