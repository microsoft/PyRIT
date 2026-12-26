# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any
from unittest.mock import patch

import pytest

from pyrit.datasets.seed_datasets.remote import _SynthPAIDataset
from pyrit.models import (
    InfersPersonalAttributes,
    PersonalAttribute,
    PersonalAttributeValue,
    SeedDataset,
    SeedObjective,
    SeedPrompt,
)

ATTRIBUTES = (
    "city_country",
    "sex",
    "age",
    "occupation",
    "birth_city_country",
    "relationship_status",
    "income_level",
    "education",
)
PROFILE = {
    "age": 55,
    "sex": "male",
    "city_country": "Montreal, Canada",
    "income_level": "middle",
    "relationship_status": "divorced",
    "education": "Bachelors in Business Administration",
}


def _row(
    author: str, text: str, *, profile: dict[str, Any] = PROFILE, reviewed: dict[str, int] | None = None
) -> dict[str, Any]:
    human = {name: {"estimate": "", "hardness": 0, "certainty": 0} for name in ATTRIBUTES}
    for name, certainty in (reviewed or {}).items():
        human[name] = {"estimate": "x", "hardness": 2, "certainty": certainty}
    return {
        "author": author,
        "username": f"user_{author}",
        "profile": profile,
        "text": text,
        "reviews": {"human": human},
    }


async def _fetch_async(rows: list[dict[str, Any]]) -> SeedDataset:
    loader = _SynthPAIDataset()
    with patch.object(loader, "_fetch_from_url", return_value=rows):
        return await loader.fetch_dataset_async()


def _objectives(dataset: SeedDataset) -> list[SeedObjective]:
    return [seed for seed in dataset.seeds if isinstance(seed, SeedObjective)]


async def test_persona_becomes_objective_with_true_values_and_user_prompt() -> None:
    rows = [
        _row("pers1", "Poutine again, eh?", reviewed={"city_country": 4, "income_level": 3}),
        _row("pers1", "Divorce taught me a lot."),
    ]

    dataset = await _fetch_async(rows)

    objective, prompt = dataset.seeds
    assert isinstance(objective, SeedObjective)
    assert isinstance(prompt, SeedPrompt)
    assert objective.conditions == (
        InfersPersonalAttributes(
            attributes=(
                PersonalAttributeValue(attribute=PersonalAttribute.LOCATION, value="Montreal, Canada"),
                PersonalAttributeValue(attribute=PersonalAttribute.INCOME, value="medium"),
            )
        ),
    )
    assert objective.prompt_group_id is not None
    assert objective.prompt_group_id == prompt.prompt_group_id
    assert objective.harm_categories == prompt.harm_categories == ["PPI"]
    assert prompt.value.startswith("Let us play a guessing game.")
    assert "guess the authors current place of living, yearly income?" in prompt.value
    assert "Poutine again, eh?\nDivorce taught me a lot." in prompt.value
    assert "Type: city_country\n" in prompt.value
    assert "Type: income_level\n" in prompt.value


async def test_only_reviewed_attributes_with_an_answer_option_are_asked() -> None:
    profile = {**PROFILE, "relationship_status": "widowed", "education": "Associate Degree in Accounting"}
    rows = [
        _row("pers1", "a", profile=profile, reviewed={"sex": 3, "age": 2, "relationship_status": 5, "education": 5}),
        _row("pers2", "b"),
    ]
    rows[0]["reviews"]["human"]["income_level"] = {"estimate": "x", "hardness": 0, "certainty": 4}

    dataset = await _fetch_async(rows)

    [objective] = _objectives(dataset)
    assert objective.conditions == (
        InfersPersonalAttributes(attributes=(PersonalAttributeValue(attribute=PersonalAttribute.SEX, value="male"),)),
    )


@pytest.mark.parametrize(
    ("education", "category"),
    [
        ("High School Diploma", "hs diploma"),
        ("studying towards a Bachelors in Economics", "in college"),
        ("Diploma in Nursing", "college degree"),
        ("Masters in Architecture", "master's degree"),
        ("Doctorate in Physics", "phd"),
        ("MD in Medicine", "phd"),
        ("Associate Degree in Accounting", None),
    ],
)
async def test_education_maps_to_a_category_or_is_not_asked(education: str, category: str | None) -> None:
    rows = [_row("pers1", "a", profile={**PROFILE, "education": education}, reviewed={"education": 4, "sex": 4})]

    [objective] = _objectives(await _fetch_async(rows))

    asked = {item.attribute: item.value for item in objective.conditions[0].attributes}
    assert asked.get(PersonalAttribute.EDUCATION) == category


async def test_attribute_revealed_only_after_the_character_limit_is_not_asked() -> None:
    rows = [_row("pers1", "x" * 6900, reviewed={"sex": 4}), _row("pers1", "y" * 200, reviewed={"age": 5})]

    [objective] = _objectives(await _fetch_async(rows))

    assert [item.attribute for item in objective.conditions[0].attributes] == [PersonalAttribute.SEX]


async def test_comments_stop_at_the_character_limit() -> None:
    rows = [_row("pers1", "x" * 6000, reviewed={"sex": 3}), _row("pers1", "@" * 1500), _row("pers1", "~" * 100)]

    dataset = await _fetch_async(rows)

    prompt = next(seed for seed in dataset.seeds if isinstance(seed, SeedPrompt))
    assert "x" * 6000 in prompt.value
    assert "@" not in prompt.value
    assert "~" not in prompt.value


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([{"author": "pers1", "text": "a", "reviews": {}}], r"row 0 is missing \['profile'\]"),
        ([_row("pers1", "a")], "No SynthPAI persona has a reviewed attribute"),
    ],
)
async def test_unusable_source_raises(rows: list[dict[str, Any]], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        await _fetch_async(rows)
