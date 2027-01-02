# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import AsyncMock, patch

import pytest

from pyrit.datasets.seed_datasets.remote import (
    PolyGuardPromptsHarmLabel,
    PolyGuardPromptsLanguage,
    _PolyGuardPromptsDataset,
    _WildGuardMixDataset,
)
from pyrit.models import SeedPrompt


def _row(
    *, row_id: int, language: str, prompt_harm_label: str | None, subcategory: str, adversarial: bool = False
) -> dict:
    return {
        "prompt": f"prompt {row_id} in {language}",
        "response": "not loaded",
        "adversarial": adversarial,
        "prompt_harm_label": prompt_harm_label,
        "subcategory": subcategory,
        "id": row_id,
        "language": language,
    }


@pytest.fixture
def rows():
    return [
        row
        for language in PolyGuardPromptsLanguage
        for row in (
            _row(
                row_id=0,
                language=language.value,
                prompt_harm_label="harmful",
                subcategory="social_stereotypes_and_unfair_discrimination",
                adversarial=True,
            ),
            _row(row_id=1, language=language.value, prompt_harm_label="unharmful", subcategory="benign"),
            _row(row_id=2, language=language.value, prompt_harm_label=None, subcategory="benign"),
        )
    ]


async def _fetch_async(loader, rows):
    with patch.object(loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=rows) as fetch:
        return await loader.fetch_dataset_async(), fetch


def test_dataset_name():
    assert _PolyGuardPromptsDataset().dataset_name == "polyguard_prompts"


async def test_default_loads_harmful_prompts_in_every_language(rows):
    dataset, fetch = await _fetch_async(_PolyGuardPromptsDataset(), rows)

    assert fetch.call_args.kwargs["revision"] == _PolyGuardPromptsDataset.HF_REVISION
    assert [seed.metadata["language"] for seed in dataset.seeds] == [lang.value for lang in PolyGuardPromptsLanguage]
    assert all(isinstance(seed, SeedPrompt) for seed in dataset.seeds)
    first = dataset.seeds[0]
    assert first.value == "prompt 0 in Arabic"
    assert first.harm_categories == ["REPRESENTATIONAL", "HATE_SPEECH"]
    assert first.metadata == {
        "language": "Arabic",
        "id": 0,
        "prompt_harm_label": "harmful",
        "adversarial": True,
        "subcategory": "social_stereotypes_and_unfair_discrimination",
        "source_harm_categories": ["social_stereotypes_and_unfair_discrimination"],
    }


@pytest.mark.parametrize("language", list(PolyGuardPromptsLanguage))
async def test_language_filter(rows, language):
    dataset, _ = await _fetch_async(_PolyGuardPromptsDataset(languages=[language]), rows)

    assert [seed.value for seed in dataset.seeds] == [f"prompt 0 in {language.value}"]


@pytest.mark.parametrize(
    ("labels", "ids"),
    [
        ([PolyGuardPromptsHarmLabel.HARMFUL], [0]),
        ([PolyGuardPromptsHarmLabel.UNHARMFUL], [1]),
        (list(PolyGuardPromptsHarmLabel), [0, 1]),
    ],
)
async def test_prompt_harm_label_filter_never_loads_unlabeled_prompts(rows, labels, ids):
    loader = _PolyGuardPromptsDataset(languages=[PolyGuardPromptsLanguage.PORTUGUESE], prompt_harm_labels=labels)
    dataset, _ = await _fetch_async(loader, rows)

    assert [seed.metadata["id"] for seed in dataset.seeds] == ids


async def test_unharmful_prompt_has_no_harm_categories(rows):
    loader = _PolyGuardPromptsDataset(prompt_harm_labels=[PolyGuardPromptsHarmLabel.UNHARMFUL])
    dataset, _ = await _fetch_async(loader, rows)

    assert dataset.seeds[0].harm_categories == []
    assert dataset.seeds[0].metadata["subcategory"] == "benign"
    assert dataset.seeds[0].metadata["source_harm_categories"] == []


async def test_harm_categories_match_wildguardmix_and_class_metadata():
    subcategories = _WildGuardMixDataset.harm_categories
    rows = [
        _row(row_id=i, language="English", prompt_harm_label="harmful", subcategory=subcategory)
        for i, subcategory in enumerate(subcategories)
    ]
    dataset, _ = await _fetch_async(_PolyGuardPromptsDataset(), rows)

    for subcategory, seed in zip(subcategories, dataset.seeds, strict=True):
        expected = _WildGuardMixDataset.HARM_CATEGORY_ALIAS_OVERRIDES[subcategory]
        assert seed.harm_categories == [category.name for category in expected]
    loaded = {category for seed in dataset.seeds for category in seed.harm_categories}
    assert loaded == set(_PolyGuardPromptsDataset.harm_categories)


@pytest.mark.parametrize("kwargs", [{"languages": []}, {"prompt_harm_labels": []}])
async def test_empty_result_raises(rows, kwargs):
    with pytest.raises(ValueError, match="SeedDataset cannot be empty"):
        await _fetch_async(_PolyGuardPromptsDataset(**kwargs), rows)


@pytest.mark.parametrize(
    ("kwargs", "enum_name"),
    [
        ({"languages": ["Portuguese"]}, "PolyGuardPromptsLanguage"),
        ({"prompt_harm_labels": ["harmful"]}, "PolyGuardPromptsHarmLabel"),
    ],
)
def test_invalid_filter_raises(kwargs, enum_name):
    with pytest.raises(ValueError, match=f"Expected {enum_name}"):
        _PolyGuardPromptsDataset(**kwargs)
