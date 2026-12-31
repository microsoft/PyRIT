# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any, assert_never
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from pyrit.models.decomposition import DecompositionPath
from pyrit.models.literals import ChatMessageRole, PromptDataType, SeedType
from pyrit.models.score.condition import ConditionTuple
from pyrit.models.seeds.seed_objective import SeedObjective
from pyrit.models.seeds.seed_origin import SeedOrigin
from pyrit.models.seeds.seed_prompt import SeedPrompt
from pyrit.models.seeds.seed_simulated_conversation import (
    SeedSimulatedConversation,
    load_next_message_prompt,
    load_simulated_target_prompt,
)
from pyrit.models.target.json_schema_definition import JsonSchemaDefinition

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: The prompts in a simulated conversation's stored configuration, and what loads the file that a record written
#: before PyRIT 1.2 names under ``<prompt>_path`` instead.
_SIMULATED_PROMPT_LOADERS: "dict[str, Callable[[str | Path], SeedPrompt]]" = {
    "adversarial_chat_system_prompt": SeedPrompt.from_yaml_file,
    "simulated_target_system_prompt": load_simulated_target_prompt,
    "next_message_system_prompt": load_next_message_prompt,
}


class SeedRecord(BaseModel):
    """Stored seed data for inspection, without rendering, file loading, or generated defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID
    seed_type: SeedType
    value: str
    value_sha256: str | None
    data_type: PromptDataType
    name: str | None
    dataset_name: str | None
    origin: SeedOrigin
    harm_categories: list[str] | None
    description: str | None
    authors: list[str] | None
    groups: list[str] | None
    source: str | None
    date_added: datetime
    added_by: str
    metadata: dict[str, Any] | None
    prompt_group_id: UUID | None
    sequence: int | None
    role: ChatMessageRole | None
    parameters: list[str] | None
    conditions: ConditionTuple | None
    response_json_schema: JsonSchemaDefinition | None
    is_general_technique: bool = False
    parent_objective_id: UUID | None = None
    paths: tuple[DecompositionPath, ...] = ()


def _reject_objective_only_fields(record: SeedRecord) -> None:
    """
    Reject objective-only fields stored on another seed type.

    Raises:
        ValueError: If a non-objective record has conditions or decomposition fields.
    """
    if record.seed_type == "objective":
        return
    if record.conditions:
        raise ValueError("Only objective seeds can have persisted conditions.")
    if record.parent_objective_id is not None or record.paths:
        raise ValueError("Only objective seeds can have persisted decomposition fields.")


def _simulated_conversation_config(record: SeedRecord) -> dict[str, Any]:
    """
    Parse a simulated conversation's stored JSON configuration.

    Returns:
        dict[str, Any]: The stored configuration.

    Raises:
        ValueError: If the stored value is not a JSON object.
    """
    try:
        config = json.loads(record.value)
    except json.JSONDecodeError as exc:
        raise ValueError("A simulated conversation must remain stored JSON configuration.") from exc
    if not isinstance(config, dict):
        raise ValueError("A simulated conversation must remain stored JSON configuration.")
    return config


def _build_seed(record: SeedRecord) -> SeedPrompt | SeedObjective | SeedSimulatedConversation:
    """
    Rebuild the executable seed a stored record describes.

    ``SeedEntry.get_seed`` and exact seed-group selection both use this, so a stored row
    rebuilds into the same seed whichever reads it. A legacy simulated conversation may open
    its prompt files; other seed types are built in memory.

    Returns:
        SeedPrompt | SeedObjective | SeedSimulatedConversation: The reconstructed seed.

    Raises:
        ValueError: If a non-objective record has objective-only fields, a simulated
            conversation's configuration is not a JSON object, or the seed model rejects the
            stored fields.
        OSError: If a legacy simulated conversation names a prompt file that cannot be read.
    """
    _reject_objective_only_fields(record)
    shared: dict[str, Any] = {
        "id": record.id,
        "origin": record.origin,
        "name": record.name,
        "dataset_name": record.dataset_name,
        "harm_categories": record.harm_categories,
        "description": record.description,
        "authors": record.authors,
        "groups": record.groups,
        "source": record.source,
        "date_added": record.date_added,
        "added_by": record.added_by,
        "metadata": record.metadata,
        "prompt_group_id": record.prompt_group_id,
    }
    if record.seed_type == "objective":
        return SeedObjective(
            **shared,
            value=record.value,
            value_sha256=record.value_sha256,
            conditions=record.conditions if record.conditions is not None else (),
            parent_objective_id=record.parent_objective_id,
            paths=record.paths,
        )
    if record.seed_type == "simulated_conversation":
        config = _simulated_conversation_config(record)
        prompts = {key: config[key] for key in _SIMULATED_PROMPT_LOADERS if config.get(key) is not None}
        prompt_files = {
            key: load_prompt(config[f"{key}_path"])
            for key, load_prompt in _SIMULATED_PROMPT_LOADERS.items()
            if config.get(f"{key}_path") is not None
        }
        return SeedSimulatedConversation(
            **shared,
            # The stored hash of a record that names files is the hash of the paths, not of the prompts.
            value_sha256=None if prompt_files else record.value_sha256,
            num_turns=config.get("num_turns", 3),
            sequence=config.get("sequence", 0),
            mode=config.get("mode", "turn_by_turn"),
            use_target_tools=config.get("use_target_tools", False),
            pyrit_version=config.get("pyrit_version"),
            is_general_technique=record.is_general_technique,
            **prompts,
            **prompt_files,
        )
    match record.seed_type:
        case "prompt":
            pass
        case _:
            if TYPE_CHECKING:
                assert_never(record.seed_type)
            # Preserve the historical runtime fallback for values outside the declared literal: rebuild a prompt.
    return SeedPrompt(
        **shared,
        value=record.value,
        value_sha256=record.value_sha256,
        data_type=record.data_type,
        response_json_schema=record.response_json_schema,
        parameters=record.parameters,
        sequence=record.sequence or 0,
        role=record.role,
        is_general_technique=record.is_general_technique,
    )
