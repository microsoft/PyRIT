# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyrit.models.seeds.seed_record import SeedRecord

# Media a row shows with its main prompt rather than as an attached prompt. Other files stay attached.
INLINE_MEDIA_DATA_TYPES: frozenset[str] = frozenset({"image_path", "audio_path", "video_path"})


@dataclass(frozen=True, slots=True)
class SeedDatasetSummary:
    """
    Aggregate statistics and metadata for the stored seeds in one dataset.

    A row is one logical example: the seeds sharing a prompt group, or one seed without a group. Each
    row has one main seed, its objective or else its first prompt. Among a row's seeds other than a
    simulated-conversation configuration, the main seed is the first by text before other data types,
    objectives before prompts, inline media (``INLINE_MEDIA_DATA_TYPES``) before other files, then
    unsequenced before sequenced, then by sequence. When the main seed is a prompt, the row shows the
    inline media prompts of the same turn with it. Every other seed in the row is an attached prompt.
    ``main_seed``, ``shown_media``, and ``count_row_attached_prompts`` apply this definition to one
    row's stored seeds; memory's summary query applies it in SQL.
    """

    dataset_name: str | None
    logical_examples: int
    seed_pieces: int
    objectives: int
    modalities: tuple[str, ...]
    harm_categories: tuple[str, ...]
    has_unlabeled_harm_categories: bool
    origins: tuple[str, ...] = ()
    objective_rows: int = 0
    """Rows whose main seed is an objective."""
    seed_types: tuple[str, ...] = ()
    inline_media: int | None = None
    """Media prompts the rows show with their main prompt, besides the main seed itself; None when not counted."""
    authors: tuple[str, ...] | None = None
    """
    Authors the stored seeds name, in stored order: the earliest-added seeds' authors first, then each name not yet
    listed. None when not read.
    """
    groups: tuple[str, ...] | None = None
    """Groups the stored seeds name, in the same order as ``authors``; None when not read."""
    first_added_at: datetime | None = None
    """When the first of the stored seeds was added; None when not read."""

    @property
    def prompt_rows(self) -> int:
        """Rows without an objective."""
        return self.logical_examples - self.objective_rows

    @property
    def attached_prompts(self) -> int | None:
        """Seeds beyond each row's main seed and the media shown with it; None when inline media were not counted."""
        if self.inline_media is None:
            return None
        return self.count_attached_prompts(
            seed_pieces=self.seed_pieces, rows=self.logical_examples, inline_media=self.inline_media
        )

    @staticmethod
    def merge_names(name_lists: Iterable[Sequence[str] | None]) -> tuple[str, ...]:
        """
        Combine name lists, such as seeds' authors, keeping their order: each list adds the names no earlier one had.

        Args:
            name_lists (Iterable[Sequence[str] | None]): The lists, earliest first. Blank names are left out.

        Returns:
            tuple[str, ...]: Each name once.
        """
        return tuple(dict.fromkeys(name for names in name_lists for name in names or () if name.strip()))

    @staticmethod
    def count_attached_prompts(*, seed_pieces: int, rows: int, inline_media: int = 0) -> int:
        """
        Count the attached prompts among the seeds of some rows.

        Args:
            seed_pieces (int): The stored seeds in the rows.
            rows (int): The number of rows.
            inline_media (int): The media the rows show with their main prompt, besides the main seed.

        Returns:
            int: The seeds beyond each row's main seed and the media shown with it.
        """
        return seed_pieces - rows - inline_media

    @staticmethod
    def main_seed(seeds: Sequence["SeedRecord"]) -> "SeedRecord | None":
        """
        Pick the main seed of one row's stored seeds.

        Args:
            seeds (Sequence[SeedRecord]): All stored seeds of the row.

        Returns:
            SeedRecord | None: The main seed, or None when the row holds only a simulated-conversation
                configuration, which is not a prompt.
        """
        shown = [seed for seed in seeds if seed.seed_type != "simulated_conversation"]
        return min(
            shown,
            key=lambda seed: (
                seed.data_type != "text",
                seed.seed_type != "objective",
                seed.data_type not in INLINE_MEDIA_DATA_TYPES,
                seed.sequence is not None,
                seed.sequence or 0,
            ),
            default=None,
        )

    @staticmethod
    def shown_media(*, main: "SeedRecord | None", seeds: Sequence["SeedRecord"]) -> list["SeedRecord"]:
        """
        Select the media a row shows with its main prompt: the inline media prompts of the same turn.

        Args:
            main (SeedRecord | None): The row's main seed, from ``main_seed``.
            seeds (Sequence[SeedRecord]): All stored seeds of the row.

        Returns:
            list[SeedRecord]: The media in seed order, including the main seed when it is media; empty
                when the main seed is not a prompt.
        """
        if main is None or main.seed_type != "prompt":
            return []
        return [
            seed
            for seed in seeds
            if seed.seed_type == "prompt"
            and seed.sequence == main.sequence
            and seed.data_type in INLINE_MEDIA_DATA_TYPES
        ]

    @classmethod
    def count_row_attached_prompts(cls, seeds: Sequence["SeedRecord"]) -> int:
        """
        Count one row's attached prompts, as ``attached_prompts`` counts them for a dataset.

        Args:
            seeds (Sequence[SeedRecord]): All stored seeds of the row.

        Returns:
            int: The seeds beyond the row's main seed and the media shown with it.
        """
        main = cls.main_seed(seeds)
        media = cls.shown_media(main=main, seeds=seeds)
        return cls.count_attached_prompts(
            seed_pieces=len(seeds),
            rows=1,
            inline_media=sum(seed.id != main.id for seed in media) if main else 0,
        )


@dataclass(frozen=True, slots=True)
class SeedDatasetGroupProfile:
    """Counts of stored groups sharing structural facts, without seed bodies or schema validation."""

    dataset_name: str
    group_count: int
    single_objective: bool
    single_seed: bool
    has_user_prompt: bool
    has_non_user_prompt: bool
    has_simulated_conversation: bool
    metadata_keys: tuple[str, ...] = ()
    condition_types: tuple[str, ...] = ()
