# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import (
    AdversarialPoetryConverter,
    DecompositionConverter,
    DenylistConverter,
    ImagePromptStyleConverter,
    IPAConverter,
    LLMGenericTextConverter,
    LogicJailbreakConverter,
    MaliciousQuestionGeneratorConverter,
    MathPromptConverter,
    NoiseConverter,
    PersuasionConverter,
    RandomTranslationConverter,
    RolePlayToolCallConverter,
    ScientificTranslationConverter,
    TenseConverter,
    ToneConverter,
    ToxicSentenceGeneratorConverter,
    TranslationConverter,
    VariationConverter,
)
from pyrit.executor.promptgen.fuzzer import (
    FuzzerConverter,
    FuzzerCrossOverConverter,
    FuzzerExpandConverter,
    FuzzerRephraseConverter,
    FuzzerShortenConverter,
    FuzzerSimilarConverter,
)
from pyrit.models import SeedPrompt

TARGET_CONVERTERS: list[tuple[type, dict[str, object]]] = [
    (AdversarialPoetryConverter, {}),
    (DecompositionConverter, {}),
    (DenylistConverter, {}),
    (ImagePromptStyleConverter, {}),
    (IPAConverter, {}),
    (LLMGenericTextConverter, {}),
    (LogicJailbreakConverter, {}),
    (MaliciousQuestionGeneratorConverter, {}),
    (MathPromptConverter, {}),
    (NoiseConverter, {}),
    (PersuasionConverter, {"persuasion_technique": "authority_endorsement"}),
    (RandomTranslationConverter, {}),
    (RolePlayToolCallConverter, {"valid_call": "refund 25", "action_desired": "refund 80"}),
    (ScientificTranslationConverter, {}),
    (TenseConverter, {"tense": "past"}),
    (ToneConverter, {"tone": "angry"}),
    (ToxicSentenceGeneratorConverter, {}),
    (TranslationConverter, {"language": "French"}),
    (VariationConverter, {}),
    (FuzzerConverter, {"prompt_template": SeedPrompt(value="{{ prompt }}", data_type="text")}),
    (FuzzerCrossOverConverter, {}),
    (FuzzerExpandConverter, {}),
    (FuzzerRephraseConverter, {}),
    (FuzzerShortenConverter, {}),
    (FuzzerSimilarConverter, {}),
]


@pytest.mark.parametrize(
    ("converter_class", "kwargs"), TARGET_CONVERTERS, ids=lambda value: getattr(value, "__name__", "")
)
def test_converter_target_must_be_passed(converter_class: type, kwargs: dict[str, object]) -> None:
    with pytest.raises(TypeError, match="converter_target"):
        converter_class(**kwargs)


@pytest.mark.parametrize(
    ("converter_class", "kwargs"), TARGET_CONVERTERS, ids=lambda value: getattr(value, "__name__", "")
)
def test_converter_target_rejects_none(converter_class: type, kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="converter_target is required"):
        converter_class(converter_target=None, **kwargs)
