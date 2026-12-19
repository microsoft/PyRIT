# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Dataset service for listing seed datasets and browsing their stored seed examples.

Wraps ``SeedDatasetProvider`` discovery and memory to list available datasets.
"""

import asyncio
import logging
import ntpath
import posixpath
import re
from collections.abc import Mapping, Sequence
from fnmatch import translate
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pyrit.backend.mappers import format_last_message_preview
from pyrit.backend.mappers.attack_mappers import resolve_client_media_url_async
from pyrit.backend.models import (
    DatasetInfo,
    DatasetListResponse,
    PaginationInfo,
)
from pyrit.backend.models.datasets import (
    DatasetDeletionResponse,
    SeedExampleDetailResponse,
    SeedExampleListResponse,
    SeedExampleSummary,
    SeedGroupSearchItem,
    SeedGroupSearchResponse,
    SeedMemberView,
    SeedPreviewMedia,
)
from pyrit.backend.services.dataset_example_fingerprint import (
    dataset_example_fingerprint,
    parse_dataset_selection_key,
)
from pyrit.backend.services.dataset_example_selection import ResolvedDatasetExample
from pyrit.common.pagination import DecodedKeysetCursor, decode_keyset_cursor, encode_keyset_cursor, fingerprint_filters
from pyrit.common.text_search import compile_like_pattern, validate_text_search
from pyrit.datasets import SeedDatasetProvider, get_recorded_generation_providers_async
from pyrit.exceptions.dataset_exception import DatasetAPIException
from pyrit.memory import CentralMemory
from pyrit.memory.dataset_lifecycle import DatasetNameConflictError
from pyrit.memory.dataset_mutation import editable_seed
from pyrit.models import (
    MEDIA_PATH_DATA_TYPES,
    DatasetExampleReference,
    DatasetFetchPolicy,
    PromptDataType,
    SeedDatasetSummary,
    SeedRecord,
    SeedType,
)
from pyrit.scenario import DatasetConfiguration, DatasetSource

logger = logging.getLogger(__name__)

_PREVIEW_MAX_LEN = 500

if TYPE_CHECKING:
    from pyrit.memory.dataset_mutation import DatasetEditingSnapshot


class DatasetService:
    """Service for listing seed datasets."""

    def __init__(self) -> None:
        """Initialize the dataset service."""
        self._memory = CentralMemory.get_memory_instance()

    async def delete_dataset_async(self, *, selection_key: str) -> DatasetDeletionResponse:
        """
        Permanently remove exact-name stored seeds and clean up their unshared owned media.

        Returns:
            DatasetDeletionResponse: Durable deletion and media-cleanup status.

        Raises:
            DatasetAPIException: If the selection is unnamed or has no stored seeds.
        """
        name = parse_dataset_selection_key(selection_key)
        if name is None:
            raise DatasetAPIException(status_code=400, message="The unnamed aggregate cannot be deleted.")
        try:
            deletion_id = await self._memory.delete_dataset_async(dataset_name=name)
        except LookupError as exc:
            raise DatasetAPIException(status_code=404, message="No stored dataset has this exact name.") from exc
        try:
            return await self.get_dataset_deletion_async(deletion_id)
        except Exception as exc:
            logger.exception("Dataset deletion cleanup interrupted: %s", deletion_id)
            raise DatasetAPIException(
                status_code=503,
                message="Seeds were deleted; cleanup requires a retry. Inspect the resource in Location.",
                cleanup_id=deletion_id,
            ) from exc

    async def get_dataset_deletion_async(self, deletion_id: UUID) -> DatasetDeletionResponse:
        """
        Read durable cleanup status and retry pending owned-media cleanup.

        Returns:
            DatasetDeletionResponse: The current cleanup outcome.

        Raises:
            DatasetAPIException: If the deletion identifier does not exist.
        """
        try:
            result = await self._memory.cleanup_dataset_media_async(operation_id=deletion_id)
        except DatasetNameConflictError as exc:
            raise DatasetAPIException(status_code=409, message="The upload is still active.") from exc
        except LookupError as exc:
            raise DatasetAPIException(status_code=404, message="Dataset deletion not found.") from exc
        return DatasetDeletionResponse.model_validate(result)

    async def list_datasets_async(
        self, *, loaded_only: bool = False, selection_key: str | None = None
    ) -> DatasetListResponse:
        """
        List all available datasets, or the one a selection key names.

        By default the response combines datasets discoverable via registered providers
        with those already loaded into memory, which is what the legacy name-list endpoint
        returned. Pass ``loaded_only=True`` to restrict the response to the memory-backed
        population; an empty memory then returns a valid empty response (#2746) whether or
        not providers are registered.

        Empty dataset names are never surfaced as a named choice: a seed with an empty
        name filters nothing in the seed queries, so selecting it would match seeds from
        every dataset. Seeds stored under an empty name are folded into the unnamed
        population instead. Named and unnamed selections live in distinct namespaces so a
        stored dataset named ``__unnamed__`` cannot collide with the unnamed population.

        Only a response for one selection key counts ``attached_prompts`` and reads ``authors``,
        ``groups``, and ``first_added_at``; the full listing leaves them null, because counting
        groups every stored row's seeds and the catalog does not show them.

        Args:
            loaded_only (bool): When True, return only datasets that have seeds in memory.
            selection_key (str | None): Restricts the response to this dataset, if it is listed.

        Returns:
            DatasetListResponse: Available datasets; none for a selection key that names no dataset,
            including a malformed one.
        """
        descriptors = await SeedDatasetProvider.get_all_dataset_descriptors_async()
        provider_names = set(descriptors)
        if selection_key is None:
            summaries = await self._memory.get_seed_dataset_summaries_async()
        else:
            try:
                dataset_name = parse_dataset_selection_key(selection_key)
            except ValueError:
                return DatasetListResponse(items=[])
            summary = await self._memory.get_seed_dataset_summary_async(dataset_name=dataset_name)
            summaries = [summary] if summary else []
        named_summaries = {summary.dataset_name: summary for summary in summaries if summary.dataset_name}

        dataset_names = set(named_summaries) if loaded_only else provider_names | set(named_summaries)
        # A registered provider downloads a fresh copy instead, so only the other stored datasets can regenerate.
        regenerable = await self._get_regenerable_names_async(set(named_summaries) - provider_names)

        items = [
            DatasetInfo(
                name=dataset_name,
                selection_key=f"dataset:named:{dataset_name}",
                loaded=dataset_name in named_summaries,
                provider_available=dataset_name in provider_names,
                regeneration_available=dataset_name in regenerable,
                provider=descriptors.get(dataset_name),
                **self._stored_facts(named_summaries.get(dataset_name)),
            )
            for dataset_name in sorted(dataset_names)
        ]

        unnamed_summary = self._merge_unnamed_summaries(summaries)
        if unnamed_summary is not None:
            items.append(
                DatasetInfo(
                    name="(unnamed)",
                    selection_key="dataset:unnamed",
                    loaded=True,
                    provider_available=False,
                    **self._stored_facts(unnamed_summary),
                )
            )

        if selection_key is not None:
            items = [item for item in items if item.selection_key == selection_key]
        return DatasetListResponse(items=items)

    async def load_dataset_async(self, *, selection_key: str) -> DatasetInfo:
        """
        Load a named dataset from its registered provider unless memory already stores it.

        Args:
            selection_key (str): The ``selection_key`` of a named dataset from ``list_datasets_async``.

        Returns:
            DatasetInfo: The dataset as listed after loading.

        Raises:
            DatasetAPIException: If the selection is the unnamed population, or the dataset is still missing
                from memory after the load.
            DatasetFetchError: If the provider raises an error while fetching, including for data it rejects;
                the shared handler answers 502 naming the dataset and the provider's error.
            ValueError: If the selection key is not valid, no registered provider supplies the dataset,
                or the fetched data fails PyRIT's checks after the fetch.
        """
        name = parse_dataset_selection_key(selection_key)
        if name is None:
            raise DatasetAPIException(status_code=400, message="The unnamed aggregate has no provider to load.")
        configuration = DatasetConfiguration(sources=[DatasetSource(name=name)])
        await configuration.prepare_async(fetch=DatasetFetchPolicy.IF_MISSING)
        listing = await self.list_datasets_async(loaded_only=True, selection_key=selection_key)
        loaded = next(iter(listing.items), None)
        if loaded is None:
            raise DatasetAPIException(status_code=502, message=f"'{name}' was still missing from memory after loading.")
        return loaded

    async def list_seed_examples_async(
        self,
        *,
        selection_key: str,
        limit: int = 20,
        cursor: str | None = None,
        search: str | None = None,
        value_pattern: str | None = None,
        data_types: Sequence[PromptDataType] | None = None,
        harm_categories: Sequence[str] | None = None,
        seed_types: Sequence[SeedType] | None = None,
        editable: bool = False,
    ) -> SeedExampleListResponse:
        """
        List one page of the stored logical seed examples of a dataset.

        The cursor is bound to the dataset and the filters. A cursor that is not valid for the
        request causes an error. It does not restart at the first page.

        Args:
            selection_key (str): The ``selection_key`` of a dataset from ``list_datasets_async``.
            limit (int): The maximum number of examples to return.
            cursor (str | None): The ``next_cursor`` of the previous page.
            search (str | None): Literal text that the value of a text prompt or objective must contain,
                ignoring case. Simulated-conversation configurations are not searched.
            value_pattern (str | None): A full case-insensitive LIKE pattern instead of search.
                '%' and '_' are wildcards; '/' escapes the next character.
            data_types (Sequence[PromptDataType] | None): Match examples with a member of any of these data types.
            harm_categories (Sequence[str] | None): Match examples with a member in any of these harm categories.
            seed_types (Sequence[SeedType] | None): Match examples with a member of any of these seed types.
            editable (bool): Include replacements and version from one exact-name stored snapshot.

        Returns:
            SeedExampleListResponse: The page, its pagination data, and the number of matching examples.

        Raises:
            ValueError: If the selection key or the cursor is not valid.
        """
        dataset_name = parse_dataset_selection_key(selection_key)
        validate_text_search(value=search, pattern=value_pattern)
        fingerprint = fingerprint_filters(
            filters={
                "selection_key": selection_key,
                "data_types": data_types or None,
                "harm_categories": [category.lower() for category in harm_categories] if harm_categories else None,
                "seed_types": seed_types or None,
                "search": search or None,
                "value_pattern": value_pattern,
            }
        )
        after = decode_keyset_cursor(cursor=cursor, fingerprint=fingerprint)
        if cursor and after is None:
            raise ValueError("The cursor is not valid for this dataset and these filters")

        version = None
        if editable:
            snapshot = await self._editing_snapshot_async(dataset_name)
            version = snapshot.version
            examples, total, next_after = self._editing_page(
                records=snapshot.records,
                limit=limit,
                after=after,
                data_types=data_types,
                harm_categories=harm_categories,
                seed_types=seed_types,
                search=search,
                value_pattern=value_pattern,
            )
        else:
            examples, total, next_after = await self._memory.get_seed_examples_async(
                dataset_name=dataset_name,
                limit=limit,
                after=after,
                data_types=data_types,
                harm_categories=harm_categories,
                seed_types=seed_types,
                value_search=search,
                value_pattern=value_pattern,
            )
        next_cursor = (
            encode_keyset_cursor(
                timestamp=next_after.timestamp, identifier=next_after.identifier, fingerprint=fingerprint
            )
            if next_after
            else None
        )
        items = [
            await self._summarize_async(selection_key=selection_key, example_id=example_id, seeds=seeds)
            for example_id, seeds in examples.items()
        ]
        if version is not None:
            for item in items:
                item.editable_seeds = await asyncio.to_thread(
                    self._editable_seeds, records=examples[item.example_id], version=version
                )
        return SeedExampleListResponse(
            items=items,
            version=version,
            pagination=PaginationInfo(
                limit=limit, has_more=next_after is not None, next_cursor=next_cursor, prev_cursor=cursor
            ),
            total=total,
        )

    async def search_seed_groups_async(
        self,
        *,
        selection_keys: Mapping[str, str],
        cursor_scope: str,
        limit: int,
        cursor: str | None = None,
        search: str | None = None,
        data_types: Sequence[PromptDataType] | None = None,
        harm_categories: Sequence[str] | None = None,
        seed_types: Sequence[SeedType] | None = None,
    ) -> tuple[SeedGroupSearchResponse, list[ResolvedDatasetExample]]:
        """
        List one page of the stored seed groups of several named datasets together, newest first.

        Rows are summarized as ``list_seed_examples_async`` summarizes them. A seed group stored in two
        datasets is two rows, and every filter must be matched within one row's dataset. The page's
        rows are also returned with the stored members they were read with, so a caller that builds
        them reads them once.

        Args:
            selection_keys (Mapping[str, str]): The ``selection_key`` of each dataset to search, by name.
            cursor_scope (str): What else a cursor is valid only for, such as the scenario searched for.
            limit (int): The maximum number of seed groups to return.
            cursor (str | None): The ``next_cursor`` of the previous page.
            search (str | None): Literal text that the value of a text prompt or objective must contain,
                ignoring case.
            data_types (Sequence[PromptDataType] | None): Match groups with a member of any of these data types.
            harm_categories (Sequence[str] | None): Match groups with a member in any of these harm categories.
            seed_types (Sequence[SeedType] | None): Match groups with a member of any of these seed types.

        Returns:
            tuple[SeedGroupSearchResponse, list[ResolvedDatasetExample]]: The page without issue marks,
                its pagination data, the number of matching seed groups, and the datasets searched in
                ``selection_keys`` order; and each item's reference and stored members, in item order.

        Raises:
            ValueError: If the cursor is not valid for these datasets and filters.
        """
        validate_text_search(value=search, pattern=None)
        fingerprint = fingerprint_filters(
            filters={
                "scope": cursor_scope,
                "dataset_names": sorted(selection_keys),
                "data_types": data_types or None,
                "harm_categories": [category.lower() for category in harm_categories] if harm_categories else None,
                "seed_types": seed_types or None,
                "search": search or None,
            }
        )
        after = decode_keyset_cursor(cursor=cursor, fingerprint=fingerprint)
        if cursor and after is None:
            raise ValueError("The cursor is not valid for these datasets and filters")
        if not selection_keys:
            empty = PaginationInfo(limit=limit, has_more=False, next_cursor=None, prev_cursor=cursor)
            return SeedGroupSearchResponse(items=[], pagination=empty, total=0, dataset_names=[]), []
        examples, total, next_after = await self._memory.get_dataset_seed_examples_async(
            dataset_names=list(selection_keys),
            limit=limit,
            after=after,
            data_types=data_types,
            harm_categories=harm_categories,
            seed_types=seed_types,
            value_search=search,
        )
        items = []
        rows = []
        for (name, example_id), seeds in examples.items():
            summary = await self._summarize_async(
                selection_key=selection_keys[name], example_id=example_id, seeds=seeds
            )
            items.append(
                SeedGroupSearchItem(**summary.model_dump(), dataset_name=name, selection_key=selection_keys[name])
            )
            reference = DatasetExampleReference(
                selection_key=selection_keys[name], example_id=example_id, fingerprint=summary.fingerprint
            )
            rows.append(ResolvedDatasetExample(reference=reference, members=tuple(seeds)))
        next_cursor = (
            encode_keyset_cursor(
                timestamp=next_after.timestamp,
                identifier=next_after.identifier,
                fingerprint=fingerprint,
                name=next_after.name,
            )
            if next_after
            else None
        )
        page = SeedGroupSearchResponse(
            items=items,
            pagination=PaginationInfo(
                limit=limit, has_more=next_after is not None, next_cursor=next_cursor, prev_cursor=cursor
            ),
            total=total,
            dataset_names=list(selection_keys),
        )
        return page, rows

    async def get_seed_example_async(
        self, *, selection_key: str, example_id: UUID, editable: bool = False
    ) -> SeedExampleDetailResponse | None:
        """
        Get one stored logical seed example of a dataset with all of its members.

        Args:
            selection_key (str): The ``selection_key`` of a dataset from ``list_datasets_async``.
            example_id (UUID): The ``example_id`` from the list response.
            editable (bool): Include replacements and version from one exact-name stored snapshot.

        Returns:
            SeedExampleDetailResponse | None: The example, or None if the dataset does not contain it.

        Raises:
            ValueError: If the selection key is not valid.
        """
        name = parse_dataset_selection_key(selection_key)
        version = None
        if editable:
            snapshot = await self._editing_snapshot_async(name)
            version = snapshot.version
            seeds = sorted(
                [record for record in snapshot.records if (record.prompt_group_id or record.id) == example_id],
                key=lambda record: (
                    record.seed_type != "objective",
                    record.sequence is not None,
                    record.sequence or 0,
                    str(record.id),
                ),
            )
        else:
            seeds = await self._memory.get_seed_example_async(dataset_name=name, example_id=example_id)
        if not seeds:
            return None
        members = [await self._seed_member_view_async(seed) for seed in seeds]
        summary = await self._summarize_async(
            selection_key=selection_key, example_id=example_id, seeds=members, stored_members=seeds
        )
        if version is not None:
            summary.editable_seeds = await asyncio.to_thread(self._editable_seeds, records=seeds, version=version)
        return SeedExampleDetailResponse(**summary.model_dump(), members=members, version=version)

    async def _get_regenerable_names_async(self, dataset_names: set[str]) -> set[str]:
        providers, not_regenerated = await get_recorded_generation_providers_async(
            dataset_names=dataset_names, memory=self._memory
        )
        # Listings run on every picker open, so the reasons stay below the default WARNING level. A scan that
        # keeps one of these stored copies warns with its reason.
        for name, reason in not_regenerated.items():
            logger.info("Dataset '%s' can't be generated again: %s", name, reason)
        return set(providers)

    async def _editing_snapshot_async(self, dataset_name: str | None) -> "DatasetEditingSnapshot":
        if dataset_name is None:
            raise DatasetAPIException(status_code=400, message="The unnamed aggregate cannot be edited.")
        try:
            return await self._memory.get_dataset_editing_snapshot_async(dataset_name)
        except LookupError as exc:
            raise DatasetAPIException(status_code=404, message="No stored dataset has this exact name.") from exc
        except (ValueError, TypeError) as exc:
            raise DatasetAPIException(status_code=422, message="A stored seed is not safely submit-ready.") from exc

    @staticmethod
    def _editable_seeds(*, records: Sequence[SeedRecord], version: str) -> list[dict[str, Any]]:
        try:
            return [editable_seed(record=record, version=version) for record in records]
        except (ValueError, TypeError) as exc:
            raise DatasetAPIException(
                status_code=422, message="A stored seed is not submit-ready; repair its configuration."
            ) from exc

    @staticmethod
    def _editing_pattern(pattern: str | None) -> re.Pattern[str] | None:
        if pattern is None:
            return None
        characters = iter(compile_like_pattern(pattern).lower())
        glob = ""
        for character in characters:
            if character == "/":
                character = next(characters)
            elif character == "%":
                glob += "*"
                continue
            elif character == "_":
                glob += "?"
                continue
            glob += f"[{character}]" if character in "*?[" else character
        return re.compile(translate(glob))

    @staticmethod
    def _editing_page(
        *,
        records: Sequence[SeedRecord],
        limit: int,
        after: DecodedKeysetCursor | None,
        data_types: Sequence[PromptDataType] | None,
        harm_categories: Sequence[str] | None,
        seed_types: Sequence[SeedType] | None,
        search: str | None,
        value_pattern: str | None,
    ) -> tuple[dict[UUID, list[SeedRecord]], int, DecodedKeysetCursor | None]:
        pattern = DatasetService._editing_pattern(value_pattern)
        groups: dict[UUID, list[SeedRecord]] = {}
        for record in records:
            groups.setdefault(record.prompt_group_id or record.id, []).append(record)
        matched = {
            identifier: members
            for identifier, members in groups.items()
            if (not data_types or any(seed.data_type in data_types for seed in members))
            and (not seed_types or any(seed.seed_type in seed_types for seed in members))
            and (
                not harm_categories
                or any(
                    category.lower() in {value.lower() for value in harm_categories}
                    for seed in members
                    for category in seed.harm_categories or []
                )
            )
            and (
                not search
                or any(
                    seed.data_type == "text"
                    and seed.seed_type != "simulated_conversation"
                    and search.casefold() in seed.value.casefold()
                    for seed in members
                )
            )
            and (
                pattern is None
                or any(
                    seed.data_type == "text"
                    and seed.seed_type != "simulated_conversation"
                    and pattern.fullmatch(seed.value.lower()) is not None
                    for seed in members
                )
            )
        }
        keys = {
            identifier: (min(seed.date_added for seed in members), str(identifier))
            for identifier, members in matched.items()
        }
        ordered = sorted(matched, key=lambda identifier: keys[identifier], reverse=True)
        if after is not None:
            ordered = [identifier for identifier in ordered if keys[identifier] < (after.timestamp, after.identifier)]
        page = {
            identifier: sorted(
                matched[identifier],
                key=lambda seed: (
                    seed.seed_type != "objective",
                    seed.sequence is not None,
                    seed.sequence or 0,
                    str(seed.id),
                ),
            )
            for identifier in ordered[:limit]
        }
        last = ordered[limit - 1] if len(ordered) > limit else None
        next_after = DecodedKeysetCursor(timestamp=keys[last][0], identifier=str(last)) if last is not None else None
        return page, len(matched), next_after

    @staticmethod
    async def _seed_member_view_async(seed: SeedRecord) -> SeedMemberView:
        """
        Attach a display URL without changing the stored seed value.

        Returns:
            The stored seed plus ``value_url`` for media, or null for everything else.
        """
        value_url = await resolve_client_media_url_async(value=seed.value, data_type=seed.data_type)
        return SeedMemberView.model_validate({**seed.model_dump(), "value_url": value_url})

    @staticmethod
    async def _display_url_async(seed: SeedRecord) -> str | None:
        # A member view already carries its signed URL, so a detail signs each file once.
        if isinstance(seed, SeedMemberView):
            return seed.value_url
        return await resolve_client_media_url_async(value=seed.value, data_type=seed.data_type)

    @staticmethod
    def _stored_facts(summary: SeedDatasetSummary | None) -> dict[str, Any]:
        """
        Map the stored-seed aggregates of a dataset; a dataset without stored seeds keeps the defaults.

        Returns:
            dict[str, Any]: ``DatasetInfo`` fields.
        """
        if summary is None:
            return {}
        return {
            "origins": list(summary.origins),
            "logical_examples": summary.logical_examples,
            "seed_pieces": summary.seed_pieces,
            "objectives": summary.objectives,
            "objective_rows": summary.objective_rows,
            "prompt_rows": summary.prompt_rows,
            "attached_prompts": summary.attached_prompts,
            "seed_types": list(summary.seed_types),
            "modalities": list(summary.modalities),
            "harm_categories": list(summary.harm_categories),
            "has_unlabeled_harm_categories": summary.has_unlabeled_harm_categories,
            "authors": None if summary.authors is None else list(summary.authors),
            "groups": None if summary.groups is None else list(summary.groups),
            "first_added_at": summary.first_added_at,
        }

    @classmethod
    async def _summarize_async(
        cls,
        *,
        selection_key: str,
        example_id: UUID,
        seeds: Sequence[SeedRecord],
        stored_members: Sequence[SeedRecord] | None = None,
    ) -> SeedExampleSummary:
        main = SeedDatasetSummary.main_seed(seeds)
        preview, truncated = cls._preview(main)
        preview_media = [
            SeedPreviewMedia(id=seed.id, data_type=seed.data_type, value_url=await cls._display_url_async(seed))
            for seed in SeedDatasetSummary.shown_media(main=main, seeds=seeds)
        ]
        return SeedExampleSummary(
            example_id=example_id,
            # Members in one turn tie on sequence, so the first named member can change between reads.
            name=(main.name if main else None) or next((seed.name for seed in seeds if seed.name), None),
            preview=preview,
            preview_truncated=truncated,
            preview_seed_id=main.id if main else None,
            preview_seed_type=main.seed_type if main else None,
            preview_media=preview_media,
            modalities=sorted({seed.data_type for seed in seeds}),
            seed_types=sorted({seed.seed_type for seed in seeds}),
            piece_count=len(seeds),
            objective_count=sum(seed.seed_type == "objective" for seed in seeds),
            attached_prompts=SeedDatasetSummary.count_row_attached_prompts(seeds),
            harm_categories=sorted({category for seed in seeds for category in seed.harm_categories or []}),
            has_unlabeled_harm=any(not seed.harm_categories for seed in seeds),
            fingerprint=dataset_example_fingerprint(
                selection_key=selection_key,
                example_id=example_id,
                members=seeds if stored_members is None else stored_members,
            ),
        )

    @staticmethod
    def _preview(seed: SeedRecord | None) -> tuple[str, bool]:
        """
        Build the list preview of a row's main seed, or else a type label.

        Media seeds show only a file name. Standalone paths and URLs stored as text get a label.

        Returns:
            tuple[str, bool]: The preview and whether the text was shortened.
        """
        if seed is None:
            return "[Simulated conversation configuration]", False
        if seed.data_type != "text":
            label = format_last_message_preview(value=seed.value, data_type=seed.data_type)
            return (label if seed.data_type in MEDIA_PATH_DATA_TYPES and label else f"[{seed.data_type}]"), False
        value = seed.value.lstrip()
        if ntpath.isabs(value) or posixpath.isabs(value) or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
            return "[Text reference]", False
        preview = format_last_message_preview(value=seed.value, data_type="text", max_len=_PREVIEW_MAX_LEN)
        return preview or "[text]", len(seed.value) > _PREVIEW_MAX_LEN

    @staticmethod
    def _merge_unnamed_summaries(summaries: Sequence[SeedDatasetSummary]) -> SeedDatasetSummary | None:
        """
        Fold the memory groups that filter nothing (``None`` and empty names) into one entry.

        Such seeds behave identically in the seed queries, so the summary represents them
        as a single unnamed population and never as a named choice.

        Args:
            summaries (Sequence[SeedDatasetSummary]): The memory-backed dataset summaries.

        Returns:
            SeedDatasetSummary | None: One merged summary, or None when no unnamed seeds
                are stored.
        """
        unnamed = [summary for summary in summaries if not summary.dataset_name]
        if not unnamed:
            return None
        inline_media = [summary.inline_media for summary in unnamed if summary.inline_media is not None]
        # Memory reads provenance for one dataset, which it returns as one summary, so it passes through.
        provenance = unnamed[0] if len(unnamed) == 1 else None
        return SeedDatasetSummary(
            dataset_name=None,
            logical_examples=sum(summary.logical_examples for summary in unnamed),
            seed_pieces=sum(summary.seed_pieces for summary in unnamed),
            objectives=sum(summary.objectives for summary in unnamed),
            objective_rows=sum(summary.objective_rows for summary in unnamed),
            modalities=tuple(sorted({modality for summary in unnamed for modality in summary.modalities})),
            harm_categories=tuple(sorted({category for summary in unnamed for category in summary.harm_categories})),
            has_unlabeled_harm_categories=any(summary.has_unlabeled_harm_categories for summary in unnamed),
            origins=tuple(sorted({origin for summary in unnamed for origin in summary.origins})),
            seed_types=tuple(sorted({seed_type for summary in unnamed for seed_type in summary.seed_types})),
            # Counted only when every merged summary counted it.
            inline_media=sum(inline_media) if len(inline_media) == len(unnamed) else None,
            authors=provenance.authors if provenance else None,
            groups=provenance.groups if provenance else None,
            first_added_at=provenance.first_added_at if provenance else None,
        )


@lru_cache(maxsize=1)
def get_dataset_service() -> DatasetService:
    """
    Get the global dataset service instance.

    Returns:
        The singleton DatasetService instance.
    """
    return DatasetService()
