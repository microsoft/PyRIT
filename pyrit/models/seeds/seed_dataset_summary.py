# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SeedDatasetSummary:
    """
    Aggregate statistics and metadata for the stored seeds in one dataset.

    A row is one logical example: the seeds sharing a prompt group, or one seed without a group. Each
    row has one main seed, its objective or else its first prompt; every other seed in the row is an
    attached prompt.
    """

    dataset_name: str | None
    logical_examples: int
    seed_pieces: int
    objectives: int
    objective_rows: int
    modalities: tuple[str, ...]
    harm_categories: tuple[str, ...]
    has_unlabeled_harm_categories: bool
    origins: tuple[str, ...] = ()
    seed_types: tuple[str, ...] = ()

    @property
    def prompt_rows(self) -> int:
        """Rows without an objective, whose main seed is a prompt."""
        return self.logical_examples - self.objective_rows

    @property
    def attached_prompts(self) -> int:
        """Seeds beyond each row's main seed."""
        return self.count_attached_prompts(seed_pieces=self.seed_pieces, rows=self.logical_examples)

    @staticmethod
    def count_attached_prompts(*, seed_pieces: int, rows: int) -> int:
        """
        Count the attached prompts among the seeds of some rows, such as one row of a dataset.

        Args:
            seed_pieces (int): The stored seeds in the rows.
            rows (int): The number of rows.

        Returns:
            int: The seeds beyond each row's main seed.
        """
        return seed_pieces - rows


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
