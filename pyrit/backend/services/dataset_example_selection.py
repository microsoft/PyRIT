# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Resolve dataset example selections from memory into the seed groups a run receives."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pyrit.backend.services.dataset_example_fingerprint import (
    dataset_example_fingerprint,
    parse_dataset_selection_key,
)
from pyrit.backend.services.media_persistence import (
    persist_media_value_async,
    results_container_url,
    validate_blob_media_url,
    validate_local_media_path_async,
)
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import CentralMemory
from pyrit.models import (
    STAGED_UPLOAD_PREFIX,
    AttackSeedGroup,
    DatasetExampleProblem,
    DatasetExampleReference,
    DatasetExampleSelection,
    DatasetExampleSelectionError,
    ScenarioDatasetRequest,
    SeedGroupInput,
    SeedObjective,
    SeedPrompt,
    SeedRecord,
    SeedSimulatedConversation,
)
from pyrit.models.seeds.seed_record import _build_seed, _reject_objective_only_fields, _simulated_conversation_config
from pyrit.scenario import DatasetAttackConfiguration
from pyrit.scenario.core import INLINE_DATASET_NAME

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from uuid import UUID

    from pyrit.memory import MemoryInterface
    from pyrit.models import DatasetExampleSelectionErrorCode, SeedGroup, SeedGroupInputMedia
    from pyrit.scenario import ResolvedDataset

_GONE_MEDIA_DETAIL = "A media file this seed group uses no longer exists."

# Seed fields an estimate or readiness preview reads from a stored simulated conversation
# without rebuilding it.
_INSPECTION_FIELDS = {
    "id",
    "origin",
    "value",
    "value_sha256",
    "name",
    "dataset_name",
    "harm_categories",
    "description",
    "authors",
    "groups",
    "source",
    "date_added",
    "added_by",
    "metadata",
    "prompt_group_id",
    "is_general_technique",
}


@dataclass(frozen=True)
class ResolvedDatasetExample:
    """One selected example and the stored records it resolved to."""

    reference: DatasetExampleReference
    members: tuple[SeedRecord, ...]


def selection_conflicts_with_datasets(datasets: ScenarioDatasetRequest | None) -> bool:
    """
    Return whether named-dataset fields would change a selected population.

    Any field that departs from its default conflicts, so a field added to
    ``ScenarioDatasetRequest`` later cannot silently combine with an example selection.

    Returns:
        bool: True when sources, filters, limits, fetch, or a future field are set.
    """
    return datasets is not None and datasets != ScenarioDatasetRequest()


async def resolve_dataset_example_selection_async(
    *,
    selection: DatasetExampleSelection,
    memory: MemoryInterface | None = None,
) -> tuple[ResolvedDatasetExample | SeedGroupInput, ...]:
    """
    Resolve selected references to stored records in request order; typed seed groups pass through.

    The read is scoped to each reference's dataset. Missing rows are not filled from
    another dataset, regenerated, or written back. An invalid or repeated key fails at once;
    every missing or changed row is reported together.

    Args:
        selection: Client references and the fingerprints they were shown, and typed seed groups.
        memory: Memory to read. Defaults to the central memory instance.

    Returns:
        tuple[ResolvedDatasetExample | SeedGroupInput, ...]: One result per entry, in request order.

    Raises:
        DatasetExampleSelectionError: If a key is invalid or duplicated, or rows are missing or stale.
    """
    parsed = _parse_references(selection)
    loaded = await _load_references_async(parsed=parsed.values(), memory=memory or CentralMemory.get_memory_instance())
    resolved: list[ResolvedDatasetExample | SeedGroupInput] = []
    problems: list[DatasetExampleProblem] = []
    for index, entry in enumerate(selection.examples):
        if isinstance(entry, SeedGroupInput):
            resolved.append(entry)
            continue
        members = loaded.get((parsed[index][1], entry.example_id))
        problem = _reference_problem(index=index, reference=entry, members=members)
        if problem is not None:
            problems.append(problem)
        elif members:
            resolved.append(ResolvedDatasetExample(reference=entry, members=tuple(members)))
    if problems:
        raise DatasetExampleSelectionError.from_problems(problems)
    return tuple(resolved)


def _parse_references(selection: DatasetExampleSelection) -> dict[int, tuple[DatasetExampleReference, str | None]]:
    """
    Parse each stored reference's dataset, by position.

    Returns:
        dict[int, tuple[DatasetExampleReference, str | None]]: Each reference and its dataset scope.

    Raises:
        DatasetExampleSelectionError: At the first invalid or repeated key.
    """
    parsed: dict[int, tuple[DatasetExampleReference, str | None]] = {}
    seen: set[tuple[str | None, UUID]] = set()
    for index, reference in enumerate(selection.examples):
        if isinstance(reference, SeedGroupInput):
            continue
        try:
            scope = parse_dataset_selection_key(reference.selection_key)
        except ValueError as exc:
            raise _entry_error(
                index=index,
                code="invalid_key",
                detail="The selection key is not a dataset browse key.",
                reference=reference,
            ) from exc
        if (scope, reference.example_id) in seen:
            raise _entry_error(
                index=index,
                code="duplicate",
                detail="The same dataset example is selected more than once.",
                reference=reference,
            )
        seen.add((scope, reference.example_id))
        parsed[index] = (reference, scope)
    return parsed


async def _load_references_async(
    *, parsed: Iterable[tuple[DatasetExampleReference, str | None]], memory: MemoryInterface
) -> dict[tuple[str | None, UUID], list[SeedRecord]]:
    ids_by_scope: dict[str | None, list[UUID]] = {}
    for reference, scope in parsed:
        ids_by_scope.setdefault(scope, []).append(reference.example_id)
    loaded: dict[tuple[str | None, UUID], list[SeedRecord]] = {}
    for scope, example_ids in ids_by_scope.items():
        found = await memory.get_seed_examples_by_ids_async(dataset_name=scope, example_ids=example_ids)
        for example_id, members in found.items():
            loaded[(scope, example_id)] = members
    return loaded


def _reference_problem(
    *, index: int, reference: DatasetExampleReference, members: Sequence[SeedRecord] | None
) -> DatasetExampleProblem | None:
    if not members:
        code: DatasetExampleSelectionErrorCode = "missing"
        detail = "The dataset does not contain this example."
    elif (
        dataset_example_fingerprint(
            selection_key=reference.selection_key, example_id=reference.example_id, members=members
        )
        != reference.fingerprint
    ):
        code = "stale"
        detail = "The stored example changed. Refresh the dataset or choose the example again."
    else:
        return None
    return DatasetExampleProblem(
        index=index, code=code, selection_key=reference.selection_key, example_id=reference.example_id, detail=detail
    )


def _entry_error(
    *,
    index: int,
    code: DatasetExampleSelectionErrorCode,
    detail: str,
    reference: DatasetExampleReference | None = None,
) -> DatasetExampleSelectionError:
    """
    Build the error for one entry at fault, naming its stored row when it has one.

    Returns:
        DatasetExampleSelectionError: The error with the entry as its one problem.
    """
    return DatasetExampleSelectionError.from_problems(
        [
            DatasetExampleProblem(
                index=index,
                code=code,
                selection_key=None if reference is None else reference.selection_key,
                example_id=None if reference is None else reference.example_id,
                detail=detail,
            )
        ]
    )


async def persist_selection_media_async(
    selection: DatasetExampleSelection, *, created_paths: list[str]
) -> DatasetExampleSelection:
    """
    Save the media of every typed seed group to results storage, for a launch.

    Upload references are read and written as run media, once per launch however many entries
    use them. Stored paths, and stored URLs under Azure Blob results storage, as a rerun sends
    them, are checked and kept; an ``/api/media`` reference keeps the stored path it names. The
    returned selection holds only stored values, so the saved launch request, the run plan, rerun,
    and resume never depend on an upload that expires.

    Args:
        selection: The launch's selection.
        created_paths: Receives each file this call writes, so a failed launch can remove them.

    Returns:
        DatasetExampleSelection: The selection with stored media values, or the same selection without media.

    Raises:
        DatasetExampleSelectionError: ``media_unavailable`` with the entry's index, if an upload expired or
            is unknown, a stored file is gone or outside results storage, or a URL isn't stored media.
    """
    if not any(
        isinstance(entry, SeedGroupInput) and any(turn.media for turn in entry.turns) for entry in selection.examples
    ):
        return selection
    stored: dict[tuple[str, str, str | None], str] = {}
    examples = [
        await _persist_group_media_async(group=entry, index=index, created_paths=created_paths, stored=stored)
        if isinstance(entry, SeedGroupInput)
        else entry
        for index, entry in enumerate(selection.examples)
    ]
    return selection.model_copy(update={"examples": examples})


async def _persist_group_media_async(
    *, group: SeedGroupInput, index: int, created_paths: list[str], stored: dict[tuple[str, str, str | None], str]
) -> SeedGroupInput:
    """
    Replace a typed group's media values with stored ones, reusing each value this launch already stored.

    Returns:
        SeedGroupInput: The group with stored media values.
    """
    turns = []
    for turn in group.turns:
        media = []
        for item in turn.media:
            key = (item.value, item.data_type, item.mime_type)
            if key not in stored:
                stored[key] = await _stored_media_value_async(media=item, index=index, created_paths=created_paths)
            media.append(item.model_copy(update={"value": stored[key]}))
        turns.append(turn.model_copy(update={"media": media}))
    return group.model_copy(update={"turns": turns})


async def _stored_media_value_async(*, media: SeedGroupInputMedia, index: int, created_paths: list[str]) -> str:
    value = media.value
    try:
        if value.startswith(STAGED_UPLOAD_PREFIX):
            result = await persist_media_value_async(
                value=value, data_type=media.data_type, mime_type=media.mime_type, created_paths=created_paths
            )
            if result.value.lower().startswith(("http://", "https://")):
                return result.value
            # Save the canonical path a rerun's check of this file gives, so a rerun saves the same value.
            path = await validate_local_media_path_async(path=result.value)
        elif value.lower().startswith(("http://", "https://")):
            return await _stored_media_url_async(url=value)
        elif value.startswith("/api/media?"):
            # The API's own reference to a stored file resolves to that file, as it does for messages.
            path = Path((await persist_media_value_async(value=value, data_type=media.data_type)).value)
        else:
            # Any other value is a stored path. Media persistence would read a value that isn't a file as
            # base64, so check it here: containment first, so a launch can't learn what exists outside storage.
            path = await validate_local_media_path_async(path=value)
    except ValueError as exc:
        raise _entry_error(index=index, code="media_unavailable", detail=str(exc)) from exc
    if not await asyncio.to_thread(path.is_file):
        raise _entry_error(index=index, code="media_unavailable", detail=_GONE_MEDIA_DETAIL)
    return str(path)


async def _stored_media_url_async(*, url: str) -> str:
    """
    Check a media URL a launch saved: a file in the Azure Blob results container that still exists.

    Returns:
        str: The URL without a query string or fragment.

    Raises:
        ValueError: If results aren't stored in Azure Blob Storage, the URL is outside its media folders,
            or the file is gone.
    """
    container_url = results_container_url()
    if container_url is None:
        raise ValueError("Media URLs are stored only in Azure Blob results storage. Upload the file instead.")
    stored = validate_blob_media_url(url=url, container_url=container_url)
    storage = CentralMemory.get_memory_instance().results_storage_io
    if storage is None or not await storage.is_file_async(stored):
        raise ValueError(_GONE_MEDIA_DETAIL)
    return stored


def selected_examples_dataset_configuration(
    examples: Sequence[ResolvedDatasetExample | SeedGroupInput], *, inspect_only: bool = False
) -> DatasetAttackConfiguration:
    """
    Build the inline configuration that runs every selected entry, in request order within each dataset.

    Each stored example or typed seed group becomes one seed group, keyed by the dataset it was
    selected from; typed groups are keyed as inline. The scenario's techniques
    meet these groups the way they meet dataset groups: under the incompatible-technique policy
    a technique skips or adapts a group it can't run, with a warning. A resumed run passes no
    examples, since it runs the seed groups stored with it. Building may open a legacy prompt
    file, so call this off the event loop.

    Args:
        examples: The resolved selection, in request order.
        inspect_only: Represent a simulated conversation by its stored inspection data instead
            of rebuilding it, so no prompt template is loaded. Estimates and readiness previews
            use this; launch builds the executable seeds.

    Returns:
        DatasetAttackConfiguration: The selected seed groups, keyed by the dataset each was selected from.

    Raises:
        DatasetExampleSelectionError: ``unsupported``, listing every entry that can't be built into one seed group.
    """
    groups, failures = build_selected_seed_groups(examples, inspect_only=inspect_only)
    if failures:
        problems = [problem for failure in failures for problem in failure.problems]
        raise DatasetExampleSelectionError.from_problems(problems) from failures[0].__cause__
    return selected_groups_dataset_configuration(list(groups.values()))


def build_selected_seed_groups(
    examples: Sequence[ResolvedDatasetExample | SeedGroupInput], *, inspect_only: bool = False
) -> tuple[dict[int, AttackSeedGroup], list[DatasetExampleSelectionError]]:
    """
    Build each selected entry's seed group, keeping the error of each entry that can't be built.

    Building may open a legacy prompt file, so call this off the event loop.

    Args:
        examples: The resolved selection, in request order.
        inspect_only: Represent a simulated conversation by its stored inspection data, as
            ``selected_examples_dataset_configuration`` does.

    Returns:
        tuple[dict[int, AttackSeedGroup], list[DatasetExampleSelectionError]]: The built groups by
            entry position, and an ``unsupported`` error for each entry that can't be built.
    """
    groups: dict[int, AttackSeedGroup] = {}
    failures: list[DatasetExampleSelectionError] = []
    for index, example in enumerate(examples):
        try:
            groups[index] = (
                _build_typed_group(group=example, index=index)
                if isinstance(example, SeedGroupInput)
                else _build_attack_group(example=example, index=index, inspect_only=inspect_only)
            )
        except DatasetExampleSelectionError as exc:
            failures.append(exc)
    return groups, failures


def selected_groups_dataset_configuration(groups: Sequence[SeedGroup]) -> DatasetAttackConfiguration:
    """
    Build the configuration that runs already-built selected seed groups, keyed by their datasets.

    Returns:
        DatasetAttackConfiguration: The groups, keyed as ``selected_examples_dataset_configuration`` keys them.
    """
    return _SelectedExamplesConfiguration(seed_groups=list(groups))


def _build_typed_group(*, group: SeedGroupInput, index: int) -> AttackSeedGroup:
    """
    Build a typed seed group, reporting a group the models reject by its position, never its text.

    Returns:
        AttackSeedGroup: The typed group.

    Raises:
        DatasetExampleSelectionError: ``unsupported`` with the entry's index, if the models reject it.
    """
    try:
        return group.to_attack_seed_group()
    except ValueError as exc:
        raise _entry_error(index=index, code="unsupported", detail=_public_group_build_reason(exc)) from exc


class _SelectedExamplesConfiguration(DatasetAttackConfiguration):
    """
    Selected examples' seed groups, keyed by the dataset each example was selected from.

    A plain inline configuration keys its groups by ``INLINE_DATASET_NAME``. A selection keeps
    each dataset's name, so scenarios that group or name attacks by dataset treat a selected
    example like one drawn from its dataset. An example from an unnamed dataset keeps the inline key.
    """

    async def _build_groups_by_dataset_async(self) -> tuple[dict[str, list[AttackSeedGroup]], ResolvedDataset]:
        groups_by_dataset, resolved = await super()._build_groups_by_dataset_async()
        keyed: dict[str, list[AttackSeedGroup]] = {}
        for groups in groups_by_dataset.values():
            for group in groups:
                keyed.setdefault(group.seeds[0].dataset_name or INLINE_DATASET_NAME, []).append(group)
        return keyed, resolved


def _build_attack_group(*, example: ResolvedDatasetExample, index: int, inspect_only: bool) -> AttackSeedGroup:
    """
    Build one selected example's seed group.

    A group the scenario models can't construct becomes ``unsupported`` here, with the
    example id and the reason, instead of an untyped constructor error.

    Returns:
        AttackSeedGroup: The group for this selected example.

    Raises:
        DatasetExampleSelectionError: If the stored members can't be built into one group.
    """
    reference = example.reference
    try:
        seeds = [
            _seed_from_record(record=member, reference=reference, index=index, inspect_only=inspect_only)
            for member in example.members
        ]
        return AttackSeedGroup(seeds=seeds)
    except DatasetExampleSelectionError:
        raise
    except (OSError, ValueError) as exc:
        raise _entry_error(
            index=index, code="unsupported", detail=_public_group_build_reason(exc), reference=reference
        ) from exc


def _seed_from_record(
    *, record: SeedRecord, reference: DatasetExampleReference, index: int, inspect_only: bool
) -> SeedPrompt | SeedObjective | SeedSimulatedConversation:
    """
    Build a seed from stored fields with the builder ``SeedEntry.get_seed`` uses.

    Simulated conversations may open legacy prompt files. Other seed types are built in memory.
    With ``inspect_only`` a simulated conversation is represented by its stored inspection data
    and never opens a file.

    Returns:
        SeedPrompt | SeedObjective | SeedSimulatedConversation: The seed model for one stored record.

    Raises:
        MemoryDataException: If the stored record fails its own checks: a non-objective seed has
            conditions or decomposition fields, or a simulated conversation's stored configuration
            isn't a JSON object with valid ``num_turns`` and ``sequence``.
        DatasetExampleSelectionError: ``unsupported``, if the stored record can't be built, such as
            a legacy simulated conversation whose prompt file this machine doesn't have.
    """
    is_simulated = record.seed_type == "simulated_conversation"
    try:
        _reject_objective_only_fields(record)
        inspection = _simulated_conversation_for_inspection(record) if is_simulated else None
    except ValueError as exc:
        dataset = f"in dataset '{record.dataset_name}'" if record.dataset_name else "without a dataset name"
        raise MemoryDataException(message=f"Stored seed {record.id} {dataset} is damaged: {exc}") from exc
    if inspection is not None and inspect_only:
        return inspection
    try:
        return _build_seed(record)
    except (OSError, ValueError) as exc:
        prefix = "The stored simulated conversation cannot be built: " if is_simulated else ""
        raise _entry_error(
            index=index,
            code="unsupported",
            detail=f"{prefix}{_public_group_build_reason(exc)}",
            reference=reference,
        ) from exc


def _simulated_conversation_for_inspection(record: SeedRecord) -> SeedSimulatedConversation:
    """
    Represent a stored simulated conversation by its inspection data only.

    Estimates and readiness previews read a simulated conversation's type, group, ``num_turns``, and
    ``sequence``, never its prompts. This builds an unvalidated placeholder from those stored
    fields with ``model_construct``: no validator runs, so neither a legacy ``*_path`` input
    nor the default simulated-target template is loaded. The placeholder is never executed;
    launch rebuilds the seed with the shared stored-seed builder.

    Returns:
        SeedSimulatedConversation: An inert placeholder carrying the stored inspection data.

    Raises:
        ValueError: If the stored configuration is not JSON or has invalid ``num_turns`` or
            ``sequence`` values.
    """
    config = _simulated_conversation_config(record)
    num_turns = config.get("num_turns", 3)
    sequence = config.get("sequence", 0)
    if (
        not isinstance(num_turns, int)
        or isinstance(num_turns, bool)
        or num_turns <= 0
        or not isinstance(sequence, int)
        or isinstance(sequence, bool)
        or sequence < 0
    ):
        raise ValueError("num_turns must be a positive integer and sequence a non-negative integer.")
    stored = record.model_dump(include=_INSPECTION_FIELDS, exclude_none=True)
    return SeedSimulatedConversation.model_construct(
        **stored,
        num_turns=num_turns,
        sequence=sequence,
        pyrit_version=config.get("pyrit_version"),
        adversarial_chat_system_prompt=None,
        simulated_target_system_prompt=None,
        next_message_system_prompt=None,
    )


def _public_group_build_reason(exc: BaseException) -> str:
    """
    Return a group-construction reason that does not repeat stored seed text.

    Returns:
        str: The constructor's reason, without seed values or the raw input payload.
    """
    messages: list[str] = []
    errors = getattr(exc, "errors", None)
    if callable(errors):
        for error in errors():
            message = error.get("msg") if isinstance(error, dict) else None
            if isinstance(message, str):
                messages.append(message)
    if not messages:
        messages.append(str(exc))
    cleaned: list[str] = []
    for message in messages:
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        message = message.split(" Seeds (", 1)[0].strip()
        if message and message not in cleaned:
            cleaned.append(message)
    return "; ".join(cleaned) or "The stored example cannot be built into one attack group."
