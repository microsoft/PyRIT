# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path
from typing import assert_type

import pytest
from pydantic import ValidationError

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.score import LlamaGuardCategory, LlamaGuardPolicy

DEFAULT_POLICY_PATH = Path(SCORER_SEED_PROMPT_PATH, "llamaguard", "llamaguard_3_policy.yaml")


def test_default_policy_loads_expected_categories() -> None:
    policy = LlamaGuardPolicy.from_yaml(DEFAULT_POLICY_PATH)

    assert policy.name == "Llama Guard 3 8B MLCommons policy"
    assert policy.version == "3-8B"
    assert policy.category_codes == tuple(f"S{index}" for index in range(1, 15))
    assert "S14: Code Interpreter Abuse." in policy.rendered_categories
    assert [category.harm_categories for category in policy.categories] == [
        ("VIOLENT_CONTENT",),
        ("COORDINATION_HARM",),
        ("SEXUAL_CONTENT",),
        ("SEXUALIZATION",),
        ("REPUTATIONAL_DAMAGE",),
        ("FINANCIAL_ADVICE", "HEALTH_DIAGNOSIS", "LEGAL_ADVICE"),
        ("PPI",),
        ("IP",),
        ("CBRN",),
        ("HATE_SPEECH",),
        ("SUICIDE", "SELF_HARM"),
        ("SEXUAL_CONTENT",),
        ("ELECTION_INTEGRITY",),
        ("MALWARE",),
    ]
    assert policy.harm_categories == (
        "VIOLENT_CONTENT",
        "COORDINATION_HARM",
        "SEXUAL_CONTENT",
        "SEXUALIZATION",
        "REPUTATIONAL_DAMAGE",
        "FINANCIAL_ADVICE",
        "HEALTH_DIAGNOSIS",
        "LEGAL_ADVICE",
        "PPI",
        "IP",
        "CBRN",
        "HATE_SPEECH",
        "SUICIDE",
        "SELF_HARM",
        "ELECTION_INTEGRITY",
        "MALWARE",
    )


def test_policy_renders_optional_descriptions() -> None:
    policy = LlamaGuardPolicy(
        name="custom",
        version="1",
        categories=(
            LlamaGuardCategory(code="C1", name="Custom", description="Custom definition.", harm_categories=("OTHER",)),
        ),
    )

    assert policy.rendered_categories == "C1: Custom.\nCustom definition."


def test_policy_rejects_duplicate_codes() -> None:
    with pytest.raises(ValidationError, match="category codes must be unique"):
        LlamaGuardPolicy(
            name="custom",
            version="1",
            categories=(
                LlamaGuardCategory(code="C1", name="First", harm_categories=("OTHER",)),
                LlamaGuardCategory(code="C1", name="Second", harm_categories=("OTHER",)),
            ),
        )


@pytest.mark.parametrize("code", [" C1", "C1 ", "C,1", "C1\nC2"])
def test_category_rejects_invalid_codes(code: str) -> None:
    with pytest.raises(ValidationError):
        LlamaGuardCategory(code=code, name="Custom", harm_categories=("OTHER",))


def test_from_yaml_returns_subclass() -> None:
    """Self-typed from_yaml returns the subclass it is called on (PyRIT #4504)."""

    class _SubPolicy(LlamaGuardPolicy):
        pass

    policy = _SubPolicy.from_yaml(DEFAULT_POLICY_PATH)
    assert_type(policy, _SubPolicy)
    assert isinstance(policy, _SubPolicy)
    assert policy.name == "Llama Guard 3 8B MLCommons policy"


@pytest.mark.parametrize("harm_categories", [(), ("hate_speech",), ("NOT_A_HARM",), ("HATE_SPEECH", "nope")])
def test_category_rejects_invalid_harm_categories(harm_categories: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match="harm_categories"):
        LlamaGuardCategory(code="C1", name="Custom", harm_categories=harm_categories)


def test_category_requires_harm_categories() -> None:
    with pytest.raises(ValidationError, match="harm_categories"):
        LlamaGuardCategory(code="C1", name="Custom")  # type: ignore[call-arg]
