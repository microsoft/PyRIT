# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Resolve a request's list of seed groups from memory into the seed groups a run receives."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pyrit.backend.services.media_persistence import (
    persist_media_value_async,
    results_container_url,
    validate_blob_media_url,
    validate_local_media_path_async,
)
from pyrit.backend.services.seed_group_fingerprint import seed_group_fingerprint
from pyrit.backend.services.staged_media import StagedUploadExpiredError
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import CentralMemory
from pyrit.models import (
    STAGED_UPLOAD_PREFIX,
    AttackSeedGroup,
    SeedGroupInput,
    SeedGroupSelectionError,
    SeedGroupSelectionProblem,
    SeedObjective,
    SeedPrompt,
    SeedRecord,
    SeedSimulatedConversation,
    StoredSeedGroupReference,
)
from pyrit.models.seeds.seed_record import _build_seed, _reject_objective_only_fields, _simulated_conversation_config

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from uuid import UUID

    from pyrit.memory import MemoryInterface
    from pyrit.models import SeedGroupInputMedia, SeedGroupSelectionEntry, SeedGroupSelectionErrorCode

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
class ResolvedStoredSeedGroup:
    """One selected stored seed group and the stored records it resolved to."""

    reference: StoredSeedGroupReference
    members: tuple[SeedRecord, ...]


async def resolve_seed_group_list_async(
    *,
    entries: Sequence[SeedGroupSelectionEntry],
    memory: MemoryInterface | None = None,
) -> tuple[ResolvedStoredSeedGroup | SeedGroupInput, ...]:
    """
    Resolve selected references to stored records in request order; typed seed groups pass through.

    The read is scoped to each reference's dataset. Missing rows are not filled from
    another dataset, regenerated, or written back. A repeated reference fails at once;
    every missing or changed row is reported together.

    Args:
        entries: Client references and the fingerprints they were shown, and typed seed groups.
        memory: Memory to read. Defaults to the central memory instance.

    Returns:
        tuple[ResolvedStoredSeedGroup | SeedGroupInput, ...]: One result per entry, in request order.

    Raises:
        SeedGroupSelectionError: If a reference is repeated, or rows are missing or stale.
    """
    references = _stored_references(entries)
    loaded = await _load_references_async(references=references, memory=memory or CentralMemory.get_memory_instance())
    resolved: list[ResolvedStoredSeedGroup | SeedGroupInput] = []
    problems: list[SeedGroupSelectionProblem] = []
    for index, entry in enumerate(entries):
        if isinstance(entry, SeedGroupInput):
            resolved.append(entry)
            continue
        members = loaded.get((entry.dataset_name, entry.group_id))
        problem = _reference_problem(index=index, reference=entry, members=members)
        if problem is not None:
            problems.append(problem)
        elif members:
            resolved.append(ResolvedStoredSeedGroup(reference=entry, members=tuple(members)))
    if problems:
        raise SeedGroupSelectionError.from_problems(problems)
    return tuple(resolved)


def _stored_references(entries: Sequence[SeedGroupSelectionEntry]) -> list[StoredSeedGroupReference]:
    """
    List the stored references, in request order.

    Returns:
        list[StoredSeedGroupReference]: The references to stored seed groups.

    Raises:
        SeedGroupSelectionError: At the first repeated reference.
    """
    references: list[StoredSeedGroupReference] = []
    seen: set[tuple[str | None, UUID]] = set()
    for index, reference in enumerate(entries):
        if isinstance(reference, SeedGroupInput):
            continue
        if (reference.dataset_name, reference.group_id) in seen:
            raise _entry_error(
                index=index,
                code="duplicate",
                detail="The same stored seed group is selected more than once.",
                reference=reference,
            )
        seen.add((reference.dataset_name, reference.group_id))
        references.append(reference)
    return references


async def _load_references_async(
    *, references: Iterable[StoredSeedGroupReference], memory: MemoryInterface
) -> dict[tuple[str | None, UUID], list[SeedRecord]]:
    ids_by_dataset: dict[str | None, list[UUID]] = {}
    for reference in references:
        ids_by_dataset.setdefault(reference.dataset_name, []).append(reference.group_id)
    loaded: dict[tuple[str | None, UUID], list[SeedRecord]] = {}
    for dataset_name, group_ids in ids_by_dataset.items():
        found = await memory.get_seed_group_members_by_ids_async(dataset_name=dataset_name, group_ids=group_ids)
        for group_id, members in found.items():
            loaded[(dataset_name, group_id)] = members
    return loaded


def _reference_problem(
    *, index: int, reference: StoredSeedGroupReference, members: Sequence[SeedRecord] | None
) -> SeedGroupSelectionProblem | None:
    if not members:
        code: SeedGroupSelectionErrorCode = "missing"
        detail = "The dataset does not contain this seed group."
    elif (
        seed_group_fingerprint(dataset_name=reference.dataset_name, group_id=reference.group_id, members=members)
        != reference.fingerprint
    ):
        code = "stale"
        detail = "The stored seed group changed after it was added. Use its latest version or remove it."
    else:
        return None
    return SeedGroupSelectionProblem(
        index=index, code=code, dataset_name=reference.dataset_name, group_id=reference.group_id, detail=detail
    )


def _entry_error(
    *,
    index: int,
    code: SeedGroupSelectionErrorCode,
    detail: str,
    reference: StoredSeedGroupReference | None = None,
) -> SeedGroupSelectionError:
    """
    Build the error for one entry at fault, naming its stored row when it has one.

    Returns:
        SeedGroupSelectionError: The error with the entry as its one problem.
    """
    return SeedGroupSelectionError.from_problems(
        [
            SeedGroupSelectionProblem(
                index=index,
                code=code,
                dataset_name=None if reference is None else reference.dataset_name,
                group_id=None if reference is None else reference.group_id,
                detail=detail,
            )
        ]
    )


async def persist_seed_group_media_async(
    entries: Sequence[SeedGroupSelectionEntry], *, created_paths: list[str]
) -> list[SeedGroupSelectionEntry]:
    """
    Save the media of every typed seed group to results storage, for a launch.

    Upload references are read and written as run media, once per launch however many entries
    use them. Stored paths, and stored URLs under Azure Blob results storage, as a rerun sends
    them, are checked and kept; an ``/api/media`` reference keeps the stored path it names. The
    returned list holds only stored values, so the saved launch request, the run plan, rerun,
    and resume never depend on an upload that expires.

    Args:
        entries: The launch's list.
        created_paths: Receives each file this call writes, so a failed launch can remove them.

    Returns:
        list[SeedGroupSelectionEntry]: The entries with stored media values.

    Raises:
        SeedGroupSelectionError: ``media_unavailable`` with the entry's index, if an upload expired or
            is unknown, a stored file is gone or outside results storage, or a URL isn't stored media.
    """
    stored: dict[tuple[str, str, str | None], str] = {}
    return [
        await _persist_group_media_async(group=entry, index=index, created_paths=created_paths, stored=stored)
        if isinstance(entry, SeedGroupInput)
        else entry
        for index, entry in enumerate(entries)
    ]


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
            try:
                result = await persist_media_value_async(
                    value=value, data_type=media.data_type, mime_type=media.mime_type, created_paths=created_paths
                )
            except StagedUploadExpiredError as exc:
                # A typed seed group's file can't be attached again from the list, so say what can be done.
                raise ValueError(
                    "The attachment's upload expired. Remove this seed group from the list and add it again."
                ) from exc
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


def build_listed_seed_groups(
    entries: Sequence[ResolvedStoredSeedGroup | SeedGroupInput], *, inspect_only: bool = False
) -> list[AttackSeedGroup]:
    """
    Build every entry's seed group, in request order.

    Building may open a legacy prompt file, so call this off the event loop.

    Args:
        entries: The resolved list, in request order.
        inspect_only: Represent a simulated conversation by its stored inspection data instead
            of rebuilding it, so no prompt template is loaded. Estimates and readiness
            use this; launch builds the executable seeds.

    Returns:
        list[AttackSeedGroup]: One seed group per entry.

    Raises:
        SeedGroupSelectionError: ``unsupported``, listing every entry that can't be built into one seed group.
    """
    groups, failures = build_selected_seed_groups(entries, inspect_only=inspect_only)
    if failures:
        problems = [problem for failure in failures for problem in failure.problems]
        raise SeedGroupSelectionError.from_problems(problems) from failures[0].__cause__
    return list(groups.values())


def build_selected_seed_groups(
    entries: Sequence[ResolvedStoredSeedGroup | SeedGroupInput], *, inspect_only: bool = False
) -> tuple[dict[int, AttackSeedGroup], list[SeedGroupSelectionError]]:
    """
    Build each selected entry's seed group, keeping the error of each entry that can't be built.

    Building may open a legacy prompt file, so call this off the event loop.

    Args:
        entries: The resolved list, in request order.
        inspect_only: Represent a simulated conversation by its stored inspection data, as
            ``build_listed_seed_groups`` does.

    Returns:
        tuple[dict[int, AttackSeedGroup], list[SeedGroupSelectionError]]: The built groups by
            entry position, and an ``unsupported`` error for each entry that can't be built.
    """
    groups: dict[int, AttackSeedGroup] = {}
    failures: list[SeedGroupSelectionError] = []
    for index, entry in enumerate(entries):
        try:
            groups[index] = (
                _build_typed_group(group=entry, index=index)
                if isinstance(entry, SeedGroupInput)
                else _build_attack_group(stored=entry, index=index, inspect_only=inspect_only)
            )
        except SeedGroupSelectionError as exc:
            failures.append(exc)
    return groups, failures


def _build_typed_group(*, group: SeedGroupInput, index: int) -> AttackSeedGroup:
    """
    Build a typed seed group, reporting a group the models reject by its position, never its text.

    Returns:
        AttackSeedGroup: The typed group.

    Raises:
        SeedGroupSelectionError: ``unsupported`` with the entry's index, if the models reject it.
    """
    try:
        return group.to_attack_seed_group()
    except ValueError as exc:
        raise _entry_error(index=index, code="unsupported", detail=_public_group_build_reason(exc)) from exc


def _build_attack_group(*, stored: ResolvedStoredSeedGroup, index: int, inspect_only: bool) -> AttackSeedGroup:
    """
    Build one selected stored seed group.

    A group the scenario models can't construct becomes ``unsupported`` here, with the
    group id and the reason, instead of an untyped constructor error.

    Returns:
        AttackSeedGroup: The group for this selected stored seed group.

    Raises:
        SeedGroupSelectionError: If the stored members can't be built into one group.
    """
    reference = stored.reference
    try:
        seeds = [
            _seed_from_record(record=member, reference=reference, index=index, inspect_only=inspect_only)
            for member in stored.members
        ]
        return AttackSeedGroup(seeds=seeds)
    except SeedGroupSelectionError:
        raise
    except (OSError, ValueError) as exc:
        raise _entry_error(
            index=index, code="unsupported", detail=_public_group_build_reason(exc), reference=reference
        ) from exc


def _seed_from_record(
    *, record: SeedRecord, reference: StoredSeedGroupReference, index: int, inspect_only: bool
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
        SeedGroupSelectionError: ``unsupported``, if the stored record can't be built, such as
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
    return "; ".join(cleaned) or "The stored seed group cannot be built into one attack group."
