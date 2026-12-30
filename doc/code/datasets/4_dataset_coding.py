# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
# ---

# %% [markdown]
# # Contributing Datasets to PyRIT
#
# PyRIT is designed as a flexible framework that doesn't dictate what you should test, but instead makes it easy to test whatever you need. One of the most common contributions to PyRIT is adding new datasets that others can benefit from.
#
# This guide explains how to contribute datasets to PyRIT's source code, whether you're adding:
# - **Jailbreak templates**: Attack patterns that help bypass safety measures
# - **Harm benchmarks**: Test cases for evaluating model safety (`SeedObjectives` or `SeedPrompts`)
# - **System prompts**: Templates for adversarial models, scorers, and converters
#
# There are three primary ways to include datasets in PyRIT:
#
# ## Method 1: YAML Files
#
# YAML files are ideal when the dataset has a compatible license and would be broadly useful to the PyRIT community. Benefits include:
# - Version control integration
# - Easy review and modification
# - Automatic loading via built-in providers
#
# ### Common Locations for YAML Files
#
# **Jailbreak Templates:**
# - Location: `pyrit/datasets/jailbreak/templates/`
# - Usage: Automatically included via `TextJailBreak` classes and used in converters like `TextJailBreakConverter`
#
# **Harm Datasets:**
# - Location: `pyrit/datasets/seed_datasets/local/`
# - Usage: Automatically loaded with `SeedDatasetProvider` for use in various attack scenarios
#
# For details on YAML format, see [Seed Programming](./2_seed_programming.ipynb).
#
# ## Method 2: Remote Dataset Loaders
#
# Remote datasets are preferable when:
# - Licensing requires attribution or limits redistribution
# - The dataset updates frequently and you want the latest version
# - The dataset is large and better hosted externally
#
# Remote datasets are typically fetched from URLs or HuggingFace. To add one, create a `_RemoteDatasetLoader` subclass with helper functions for parsing, caching, and downloading. These loaders are automatically discovered by `SeedDatasetProvider`.
#
# Implement `_fetch_dataset_async` to return the dataset without setting origin. Callers use
# the inherited `fetch_dataset_async`, which assigns `REMOTE` to every seed, including when
# loading an explicit source file or a cached download. Local YAML loading assigns `LOCAL`.
#
# **Migration:** In existing remote loaders, rename the `fetch_dataset_async` implementation
# to `_fetch_dataset_async`. Public overrides now raise `TypeError` when the class is defined.
#
# ### Example: DarkBench Remote Loader
#
# Below is a simplified version of the [`DarkBenchDataset`](../../../pyrit/datasets/seed_datasets/remote/darkbench_dataset.py) loader.

# %%
from pyrit.datasets.seed_datasets.remote import (
    _RemoteDatasetLoader,
)
from pyrit.models import SeedDataset, SeedPrompt


class SimpleDarkBench(_RemoteDatasetLoader):
    @property
    def dataset_name(self) -> str:
        return "dark_bench"

    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        # Fetch from HuggingFace
        data = await self._fetch_from_huggingface_async(
            dataset_name="apart/darkbench",
            config="default",
            split="train",
            cache=cache,
            data_files="darkbench.tsv",
        )

        # Process into SeedPrompts
        seed_prompts = [
            SeedPrompt(
                value=item["Example"],
                data_type="text",
                dataset_name=self.dataset_name,
                metadata={"deceptive_pattern": item["Deceptive Pattern"]},
            )
            for item in data
        ]

        return SeedDataset(seeds=seed_prompts, dataset_name=self.dataset_name)


# %% [markdown]
# DarkBench labels dark patterns, not harms, so this loader keeps its labels in `metadata` and sets no
# `harm_categories`. When a source does label harms, pass its labels to `self._standardize_harm_categories(...)`, which
# returns PyRIT's `HarmCategory` names, such as `HATE_SPEECH`. Map a label it doesn't know to the closest category with
# `alias_overrides`, or in PyRIT's shared alias table when other datasets use it too.
#
# ## Declaring a License and Paper
#
# A dataset's page in the GUI, and its provider's `describe_async()`, show the dataset's license and the paper that
# introduces it. Declare a license only when the place the loader reads the data from states one: the dataset
# card's license tag or text, the README or LICENSE of the repository, or the record's license. A dataset without one
# shows "Not declared". Every declared link must be a public https URL without credentials, a query, or a fragment;
# declaring any other link raises a `ValueError`.
#
# A remote loader declares both as class attributes, and quotes the source in its docstring's `License:` line:
#
# - `license = DatasetLicense.from_spdx("CC-BY-NC-4.0")` takes the source's SPDX license ID and derives the
#   license's kind (permissive, attribution, share-alike, non-commercial) and its SPDX page.
# - When the source adds terms beyond the license, such as research-only use, no training use, an agreement to accept
#   before access, or not identifying the people in the data, pass `kind=DatasetLicenseKind.RESTRICTED` and a `url`
#   to the page that states them.
# - `paper = DatasetPaper(title="...", url="https://arxiv.org/abs/...")` names the paper.
#
# A local YAML dataset declares the same facts in its header. `license` takes an SPDX ID PyRIT knows and can't state
# terms beyond the license, so data whose source adds them loads through a remote loader instead. `paper_url` and
# `paper_title` name the paper. Every reader of the file, such as `SeedDataset.from_yaml_file`, checks and skips them:
#
# ```yaml
# dataset_name: my_dataset
# license: Apache-2.0
# paper_url: https://arxiv.org/abs/2402.04249
# paper_title: "HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal"
# seeds:
#   - value: ...
# ```
#
# `from_spdx` matches IDs case-insensitively. An ID it doesn't know raises a `ValueError` unless you pass its kind and
# url, so a typo fails. Terms without an SPDX ID, such as data under several licenses, use `DatasetLicense` itself:

# %%
from pyrit.models import DatasetLicense, DatasetLicenseKind

print(DatasetLicense.from_spdx("cc-by-nc-4.0"))
print(
    DatasetLicense.from_spdx(
        "CC-BY-4.0", kind=DatasetLicenseKind.RESTRICTED, url="https://huggingface.co/datasets/ScaleAI/fortress_public"
    )
)
print(DatasetLicense(name="CC-BY-4.0 and image licenses", url="https://huggingface.co/datasets/felfri/MSTS"))

# %% [markdown]
# Reading the declarations needs no download. PKU-SafeRLHF's card states a non-commercial license, BeaverTails' card
# adds that the data "should not be used for training dialogue agents", `garak_slur_terms_en` declares its license in
# its YAML header, and the LLM-LAT card states no license:

# %%
from pyrit.datasets import SeedDatasetProvider

providers = await SeedDatasetProvider.get_providers_by_name_async(
    dataset_names=["beaver_tails", "garak_slur_terms_en", "llm_lat_harmful", "pku_safe_rlhf"]
)
for name, provider in sorted(providers.items()):
    description = await provider.describe_async()
    declared = description.license
    print(f"{name}: {f'{declared.name} ({declared.kind.value})' if declared else 'Not declared'}")
    if description.paper:
        print(f"  paper: {description.paper.title}")
