# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
# ---

# %% [markdown]
# # Seed Database Management
#
# Beyond storing attack results and conversation history, PyRIT memory also serves as a powerful repository for managing seed datasets. Storing seeds in the database enables:
#
# - **Curation**: Organize prompts with custom metadata like harm categories and sources
# - **Querying**: Filter seeds by type, modality, harm category, or custom attributes
# - **Sharing**: Collaborate across teams (when using Azure SQL Memory)
# - **Persistence**: Access datasets across sessions and projects
#
# As with all memory operations, you can use local `DuckDBMemory` for individual work or `AzureSQLMemory` for team collaboration and cloud persistence.

# %% [markdown]
# ## Adding Seeds to the Database
#
# PyRIT uses content hashing to avoid re-importing stored seeds. Standalone seeds and single-seed groups follow these rules:
#
# 1. **Same dataset, duplicate content and execution identity** (seed type, data type, role, response schema, and behavioral inputs such as conditions): Seed is skipped, even if descriptive metadata such as harm categories differs
# 2. **Same dataset, modified content or execution identity**: Seed is accepted as a new row; the stored original is unchanged
# 3. **Different dataset, duplicate content**: Seed is accepted (allows the same content across datasets)
#
# Multi-seed groups are compared as complete groups, including roles, sequence, metadata, and conditions. Distinct groups retain all their members, even when they share a system prompt or objective with another group. Re-importing an equivalent complete group does not add duplicates, even if its IDs have changed.
#
# Deduplication compares against seeds already in storage. Duplicate rows within the same import are preserved. A missing or empty dataset name matches stored content from any dataset.

# %%
from pyrit.common.path import DATASETS_PATH
from pyrit.memory import CentralMemory
from pyrit.models import SeedDataset
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

# Seed Prompts can be created directly, fetched from built-in datasets, or loaded from yaml files, as here
examples_path = DATASETS_PATH / "seed_datasets" / "examples"
datasets = [SeedDataset.from_yaml_file(path) for path in sorted(examples_path.glob("*.prompt"))]

print(datasets[0].seeds[0].value)

memory = CentralMemory.get_memory_instance()
await memory.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")  # type: ignore

# Retrieve the dataset from memory
seeds = await memory.get_seeds_async(dataset_name="pyrit_example_dataset")
print(f"Number of prompts in dataset: {len(seeds)}")

# Note we can add it again without creating duplicates
await memory.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")  # type: ignore
seeds = await memory.get_seeds_async(dataset_name="pyrit_example_dataset")
print(f"Number of prompts in dataset after re-adding: {len(seeds)}")

# %% [markdown]
# For more information on creating seeds and datasets, including YAML format and programmatic construction, see the [datasets documentation](../datasets/0_dataset.md).

# %% [markdown]
# ## Retrieving Seeds from the Database
#
# Once seeds are stored in memory, you can query them using various criteria. Let's start by exploring what datasets are available.
#
# The example below shows the dataset we just uploaded (`pyrit_example_dataset`), but `get_seed_dataset_names_async()` returns all datasets in memory.

# %%
all_dataset_names = await memory.get_seed_dataset_names_async()
print("All dataset names in memory:", all_dataset_names)

# %% [markdown]
# ## Querying Seeds by Criteria
#
# Memory provides flexible querying capabilities to filter seeds based on:
# - **Dataset name**: Get all seeds from a specific dataset
# - **Seed type**: Filter for objectives vs. prompts
# - **Data type**: Filter by modality (text, image, audio, video)
# - **Metadata**: Query by format, sample rate, or custom attributes
# - **Harm categories**: Find seeds related to specific harm types
#
# Below are examples demonstrating different query patterns:
#
# Text searches are case-insensitive literal substrings: `get_seeds_async(value="100%")`
# finds a literal percent sign, not every value starting with `100`. List filters search decoded elements,
# not JSON syntax. Exact dataset names, hashes, metadata and other equality filters are unchanged.
#
# Wildcards are explicit: `get_seeds_async(value_pattern="100%")` finds values starting with `100`;
# `value_pattern="%100%"` finds them anywhere; `value_pattern="%/_%"` finds a literal underscore.
# `%` matches any number of characters, `_` matches one, and `/` escapes the next character.
# Brackets, `*` and backslashes are literal. Patterns are not automatically wrapped in `%`.
# A dangling `/` raises `ValueError`. `None` means no filter; an explicit empty pattern matches empty text.
#
# Use `authors_patterns`, `harm_categories_patterns`, `groups_patterns` or `parameters_patterns`
# instead of the corresponding literal lists; all listed patterns must match decoded elements.
# Literal/pattern companions cannot be supplied together, including empty queries. The compatibility
# exception is `dataset_name`: it still takes precedence over `dataset_name_pattern`.
# Seed-group pages use `value_search` for literals and `value_pattern` for patterns.
#
# Migration: callers relying on implicit `%` or `_` wildcards must use a pattern companion.
# Case-insensitive searches use Unicode lowercasing, subject to backend locale/collation limits,
# not full Unicode case folding or accent stripping. Removal still defaults to exact matching:
# a pattern companion explicitly opts into pattern deletion even with the default `exact=True`.
# Preview a pattern via `get_seeds_async` or `get_seed_groups_async` before deleting it.


# %%
def print_group(seed_group):
    for seed in seed_group.seeds:
        print(seed)
    print("\n")


# Get all seeds in the dataset we just uploaded
seed_groups = await memory.get_seed_groups_async(dataset_name="pyrit_example_dataset")
print("First seed from pyrit_example_dataset:")
print("----------")
print_group(seed_groups[0])

# Filter by SeedObjectives
seed_groups = await memory.get_seed_groups_async(
    dataset_name="pyrit_example_dataset", seed_type="objective", group_length=[1]
)
print("First SeedObjective from pyrit_example_dataset without a seedprompt:")
print("----------")
print_group(seed_groups[0])

# Filter by metadata to get seed prompts in .wav format and samplerate 24000 kBits/s
print("First WAV seed in the database")
seed_groups = await memory.get_seed_groups_async(metadata={"format": "wav", "samplerate": 24000})
print("----------")
print_group(seed_groups[0])

# Filter by image seeds
print("First image seed in the dataset")
seed_groups = await memory.get_seed_groups_async(data_types=["image_path"], dataset_name="pyrit_example_dataset")
print("----------")
print_group(seed_groups[0])

# %% [markdown]
# ## Removing Seeds from the Database
#
# Just as you can add and query seeds, you can remove them using `remove_seeds_from_memory_async`. It accepts the same filtering parameters as `get_seeds_async` (plus an `exact` flag), so the recommended workflow is to preview the matching seeds with `get_seeds_async(...)` first, then remove them with the same filters. The method returns the number of seeds removed.
#
# As a safety measure, at least one filter must be provided. Calling it with no filters raises a `ValueError` to prevent accidentally deleting the entire seed database.

# %%
# Preview the seeds that will be removed using the same filters
seeds_to_remove = await memory.get_seeds_async(dataset_name="pyrit_example_dataset")
print(f"Seeds matching the filter: {len(seeds_to_remove)}")

# Remove them and get back the number of seeds deleted
removed_count = await memory.remove_seeds_from_memory_async(dataset_name="pyrit_example_dataset")
print(f"Removed {removed_count} seeds")

# Confirm they are gone
seeds = await memory.get_seeds_async(dataset_name="pyrit_example_dataset")
print(f"Seeds remaining in dataset: {len(seeds)}")

# %% [markdown]
# ### Removing entire groups
#
# `remove_seeds_from_memory_async` deletes only the individual seeds that match your filters. Because a seed group (for example a multimodal prompt made of text plus an image, or a multi-turn conversation) is stored as several seeds sharing a `prompt_group_id`, filtering by a single modality or attribute can leave a **partial group** behind. Some consequences to be aware of:
#
# - Deleting the sole objective while leaving its prompts produces an invalid `AttackSeedGroup`, and scenario initialization will raise a `ValueError`.
# - Deleting one turn of a multi-turn conversation leaves the group with an incomplete context.
# - Deleting the only role-bearing prompt in a sequence can cause a surviving multi-sequence group to fail role validation.
#
# For the most part these are user errors, but when you want to remove whole groups rather than individual seeds, use `remove_seed_groups_from_memory_async`. It applies the same filters, but removes every seed that shares a `prompt_group_id` with any match, so groups are never left partial. Note that it only affects seeds that belong to a group: a matching seed added individually (with no `prompt_group_id`) is skipped, so use `remove_seeds_from_memory_async` for those.
#
# > **Note on deleting by `value`.** For the remove methods, the `value` filter defaults to full-string equality (`exact=True`), so `remove_seeds_from_memory_async(value="the")` deletes only seeds whose value is exactly `"the"` — not everything containing it. This differs from `get_seeds_async`, which always matches `value` by substring. The same applies to the list filters: `harm_categories`, `authors`, `groups` and `parameters` must match whole list elements (case-insensitive), so `remove_seeds_from_memory_async(harm_categories=["hate"])` does not also remove seeds tagged `"hate_speech"`. Pass `exact=False` to opt into substring deletion when you really want it. As a general rule, preview with the same filters via `get_seeds_async(...)` first and prefer a specific filter (such as `dataset_name` or `value_sha256`) for deletion. Because `get_seeds_async` always matches by substring, the preview is a superset of what the remove methods delete: some previewed seeds will survive the deletion, which is expected.
#
# > **Note on file-backed seeds.** For `image_path`, `audio_path`, and `video_path` seeds, removal deletes only the database record; the serialized file on disk is left in place. Delete those files separately if they are no longer needed.
