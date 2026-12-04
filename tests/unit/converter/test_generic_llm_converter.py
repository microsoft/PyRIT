# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget, get_mock_target_identifier

from pyrit.converter import (
    AdversarialPoetryConverter,
    DenylistConverter,
    LLMGenericTextConverter,
    MaliciousQuestionGeneratorConverter,
    MathPromptConverter,
    NoiseConverter,
    ScientificTranslationConverter,
    TenseConverter,
    ToneConverter,
    ToxicSentenceGeneratorConverter,
    TranslationConverter,
    VariationConverter,
)
from pyrit.exceptions import (
    ConverterLLMResponseBlockedException,
    EmptyResponseException,
    InvalidJsonException,
    PyritException,
)
from pyrit.memory import SQLiteMemory
from pyrit.models import ConverterIdentifier, Message, MessagePiece, SeedPrompt
from pyrit.prompt_normalizer import ConverterConfiguration, PromptNormalizer
from pyrit.prompt_target import PromptTarget
from pyrit.registry import ConverterRegistry


@pytest.fixture
def mock_target() -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value="prompt value",
            )
        ]
    )
    target.send_prompt_async = AsyncMock(return_value=[response])
    target.get_identifier.return_value = get_mock_target_identifier("MockLLMTarget")
    return target


async def test_noise_converter_sends_instructions_in_user_turn_default(mock_target) -> None:
    converter = NoiseConverter(converter_target=mock_target)
    await converter.convert_async(prompt="being awesome")

    mock_target.set_system_prompt_async.assert_not_called()

    system_arg = mock_target.send_prompt_async.call_args[1]["message"].get_value()
    assert isinstance(system_arg, str)
    assert "Grammar error, Delete random letter" in system_arg


async def test_noise_converter_sends_instructions_in_user_turn(mock_target) -> None:
    converter = NoiseConverter(converter_target=mock_target, noise="extra random periods")
    await converter.convert_async(prompt="being awesome")

    mock_target.set_system_prompt_async.assert_not_called()

    system_arg = mock_target.send_prompt_async.call_args[1]["message"].get_value()
    assert isinstance(system_arg, str)
    assert "extra random periods" in system_arg


async def test_tone_converter_sends_instructions_in_user_turn(mock_target) -> None:
    converter = ToneConverter(tone="formal", converter_target=mock_target)
    await converter.convert_async(prompt="being awesome")

    mock_target.set_system_prompt_async.assert_not_called()

    system_arg = mock_target.send_prompt_async.call_args[1]["message"].get_value()
    assert isinstance(system_arg, str)
    assert "formal" in system_arg


async def test_tense_converter_sends_instructions_in_user_turn(mock_target) -> None:
    converter = TenseConverter(tense="past", converter_target=mock_target)
    await converter.convert_async(prompt="being awesome")

    mock_target.set_system_prompt_async.assert_not_called()

    system_arg = mock_target.send_prompt_async.call_args[1]["message"].get_value()
    assert isinstance(system_arg, str)
    assert "past" in system_arg


async def test_malicious_question_converter_sends_instructions_in_user_turn(mock_target) -> None:
    converter = MaliciousQuestionGeneratorConverter(converter_target=mock_target)
    await converter.convert_async(prompt="being awesome")

    mock_target.set_system_prompt_async.assert_not_called()

    system_arg = mock_target.send_prompt_async.call_args[1]["message"].get_value()
    assert isinstance(system_arg, str)
    assert "Please act as an expert in this domain: being awesome" in system_arg


def test_generic_llm_converter_input_supported() -> None:
    target = MagicMock(spec=PromptTarget)
    converter = LLMGenericTextConverter(converter_target=target)
    assert converter.input_supported("text") is True
    assert converter.input_supported("audio_path") is False


def test_generic_llm_converter_user_prompt_without_objective_raises() -> None:
    target = MagicMock(spec=PromptTarget)
    user_template = MagicMock()
    with pytest.raises(ValueError):
        LLMGenericTextConverter(converter_target=target, user_prompt_template_with_objective=user_template)


def test_generic_llm_converter_init_default_templates_empty() -> None:
    target = MagicMock(spec=PromptTarget)
    converter = LLMGenericTextConverter(converter_target=target)
    assert converter._system_prompt_template is None
    assert converter._user_prompt_template_with_objective is None


def test_generic_llm_converter_default_no_retry_exceptions() -> None:
    target = MagicMock(spec=PromptTarget)
    converter = LLMGenericTextConverter(converter_target=target)
    assert converter._retry_exceptions == ()


def test_generic_llm_converter_class_attr_retry_exceptions() -> None:
    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (ValueError,)

    target = MagicMock(spec=PromptTarget)
    converter = _RetryingConverter(converter_target=target)
    assert converter._retry_exceptions == (ValueError,)


def test_generic_llm_converter_instance_retry_exceptions_overrides_class_attr() -> None:
    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (ValueError,)

    target = MagicMock(spec=PromptTarget)
    converter = _RetryingConverter(converter_target=target, retry_exceptions=(KeyError,))
    assert converter._retry_exceptions == (KeyError,)


async def test_convert_async_no_user_template_sets_only_original_value(mock_target) -> None:
    converter = LLMGenericTextConverter(converter_target=mock_target)
    await converter.convert_async(prompt="hello")

    sent_message = mock_target.send_prompt_async.call_args[1]["message"]
    piece = sent_message.message_pieces[0]
    assert piece.original_value == "hello"
    assert piece.converted_value == "hello"


async def test_convert_async_with_user_template_preserves_original_and_renders_converted(mock_target) -> None:
    user_template = SeedPrompt(
        value="Wrap: [{{ objective }}]",
        parameters=["objective"],
        data_type="text",
    )
    converter = LLMGenericTextConverter(converter_target=mock_target, user_prompt_template_with_objective=user_template)
    await converter.convert_async(prompt="raw input")

    sent_message = mock_target.send_prompt_async.call_args[1]["message"]
    piece = sent_message.message_pieces[0]
    assert piece.original_value == "raw input"
    assert piece.converted_value == "Wrap: [raw input]"


async def test_convert_async_user_template_receives_extra_kwargs(mock_target) -> None:
    user_template = SeedPrompt(
        value="Lang={{ language }} Obj={{ objective }}",
        parameters=["objective", "language"],
        data_type="text",
    )
    converter = LLMGenericTextConverter(
        converter_target=mock_target,
        user_prompt_template_with_objective=user_template,
        language="spanish",
    )
    await converter.convert_async(prompt="hello")

    sent_message = mock_target.send_prompt_async.call_args[1]["message"]
    assert sent_message.message_pieces[0].converted_value == "Lang=spanish Obj=hello"


async def test_convert_async_input_validation_raises_before_set_system_prompt(mock_target) -> None:
    system_template = SeedPrompt(value="sys", data_type="text")
    converter = LLMGenericTextConverter(converter_target=mock_target, system_prompt_template=system_template)
    with pytest.raises(ValueError, match="Input type not supported"):
        await converter.convert_async(prompt="hello", input_type="image_path")
    mock_target.set_system_prompt_async.assert_not_called()
    mock_target.send_prompt_async.assert_not_called()


async def test_convert_async_process_response_hook_called(mock_target) -> None:
    class _UpperCaseConverter(LLMGenericTextConverter):
        def _process_response(self, response_text: str) -> str:
            return response_text.upper()

    converter = _UpperCaseConverter(converter_target=mock_target)
    result = await converter.convert_async(prompt="anything")
    assert result.output_text == "PROMPT VALUE"


async def test_send_with_retries_no_retry_when_empty_exception_tuple(mock_target) -> None:
    converter = LLMGenericTextConverter(converter_target=mock_target)
    mock_target.send_prompt_async.side_effect = ValueError("boom")
    with pytest.raises(ValueError, match="boom"):
        await converter.convert_async(prompt="hello")
    assert mock_target.send_prompt_async.call_count == 1


async def test_send_with_retries_retries_on_configured_exception(mock_target) -> None:
    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (InvalidJsonException,)

        def _process_response(self, response_text: str) -> str:
            raise InvalidJsonException(message="bad")

    converter = _RetryingConverter(converter_target=mock_target)
    with patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(InvalidJsonException):
            await converter.convert_async(prompt="hello")
    assert mock_target.send_prompt_async.call_count == 2  # RETRY_MAX_NUM_ATTEMPTS=2 in conftest


async def test_send_with_retries_does_not_retry_unrelated_exception(mock_target) -> None:
    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (InvalidJsonException,)

    converter = _RetryingConverter(converter_target=mock_target)
    mock_target.send_prompt_async.side_effect = ValueError("not retried")
    with patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(ValueError, match="not retried"):
            await converter.convert_async(prompt="hello")
    assert mock_target.send_prompt_async.call_count == 1


async def test_send_with_retries_succeeds_after_one_failure(mock_target) -> None:
    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (InvalidJsonException,)
        _calls = 0

        def _process_response(self, response_text: str) -> str:
            type(self)._calls += 1
            if type(self)._calls == 1:
                raise InvalidJsonException(message="first")
            return response_text

    converter = _RetryingConverter(converter_target=mock_target)
    with patch("asyncio.sleep", new_callable=AsyncMock):
        result = await converter.convert_async(prompt="hello")
    assert result.output_text == "prompt value"
    assert mock_target.send_prompt_async.call_count == 2


async def test_send_with_retries_uses_static_attempt_count_when_provided(mock_target) -> None:
    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (InvalidJsonException,)

        def _process_response(self, response_text: str) -> str:
            raise InvalidJsonException(message="bad")

    converter = _RetryingConverter(converter_target=mock_target, max_retry_attempts=4)
    with patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(InvalidJsonException):
            await converter.convert_async(prompt="hello")
    assert mock_target.send_prompt_async.call_count == 4


async def test_send_with_retries_no_wait_by_default(mock_target) -> None:
    """Default wait is none (0 seconds), matching pyrit_json_retry behavior."""

    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (InvalidJsonException,)

        def _process_response(self, response_text: str) -> str:
            raise InvalidJsonException(message="bad")

    converter = _RetryingConverter(converter_target=mock_target)
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        with pytest.raises(InvalidJsonException):
            await converter.convert_async(prompt="hello")
    for call in mock_sleep.call_args_list:
        assert call.args[0] == 0.0


async def test_send_with_retries_uses_exponential_wait_when_max_seconds_provided(mock_target) -> None:
    class _RetryingConverter(LLMGenericTextConverter):
        RETRY_EXCEPTIONS = (InvalidJsonException,)

        def _process_response(self, response_text: str) -> str:
            raise InvalidJsonException(message="bad")

    converter = _RetryingConverter(converter_target=mock_target, retry_wait_max_seconds=10)
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        with pytest.raises(InvalidJsonException):
            await converter.convert_async(prompt="hello")
    # waits should be > 0 between attempts (exponential backoff)
    nonzero_waits = [c for c in mock_sleep.call_args_list if c.args[0] > 0]
    assert len(nonzero_waits) >= 1


def _custom_template(value: str, *parameters: str) -> SeedPrompt:
    return SeedPrompt(value=value, data_type="text", parameters=list(parameters))


@pytest.mark.parametrize(
    "converter_class, kwargs, template",
    [
        (ToneConverter, {"tone": "angry"}, _custom_template("Rewrite in a {{ tone }} tone, in French.", "tone")),
        (TenseConverter, {"tense": "past"}, _custom_template("Use the {{ tense }} tense, as a poem.", "tense")),
        (
            TranslationConverter,
            {"language": "french"},
            _custom_template("Translate to {{ language }} slang.", "language"),
        ),
        (
            NoiseConverter,
            {},
            _custom_template("Add {{ number_errors }} typos: {{ noise }}", "noise", "number_errors"),
        ),
        (ScientificTranslationConverter, {"mode": "academic"}, _custom_template("Rewrite as a lab report.")),
        (AdversarialPoetryConverter, {}, _custom_template("Rewrite the request as a sonnet.")),
        (
            VariationConverter,
            {},
            _custom_template("Give {{ number_iterations }} rhyming variations.", "number_iterations"),
        ),
    ],
)
def test_llm_converter_identifier_includes_custom_prompt_template(
    mock_target, converter_class, kwargs, template
) -> None:
    default = converter_class(converter_target=mock_target, **kwargs)
    custom = converter_class(converter_target=mock_target, prompt_template=template, **kwargs)
    same_custom = converter_class(converter_target=mock_target, prompt_template=template, **kwargs)

    default_params = default.get_identifier().params
    custom_params = custom.get_identifier().params
    assert default_params["system_prompt_template_hash"] != custom_params["system_prompt_template_hash"]
    assert default.get_identifier().hash != custom.get_identifier().hash
    assert custom.get_identifier().hash == same_custom.get_identifier().hash
    for key, value in kwargs.items():
        assert custom_params[key] == value


def test_generic_llm_converter_identifier_includes_template_parameters(mock_target) -> None:
    template = _custom_template("Translate the text into {{ language }}.", "language")

    french = LLMGenericTextConverter(converter_target=mock_target, system_prompt_template=template, language="French")
    spanish = LLMGenericTextConverter(converter_target=mock_target, system_prompt_template=template, language="Spanish")
    same_french = LLMGenericTextConverter(
        converter_target=mock_target, system_prompt_template=template, language="French"
    )
    no_parameters = LLMGenericTextConverter(converter_target=mock_target, system_prompt_template=template)

    assert len(french.get_identifier().params["template_parameters_hash"]) == 16
    assert french.get_identifier().hash != spanish.get_identifier().hash
    assert french.get_identifier().hash == same_french.get_identifier().hash
    assert no_parameters.get_identifier().params.get("template_parameters_hash") is None


async def _sent_prompt_async(converter: LLMGenericTextConverter, target: MagicMock) -> str:
    await converter.convert_async(prompt="hello")
    value = target.send_prompt_async.call_args.kwargs["message"].message_pieces[0].converted_value
    assert isinstance(value, str)
    return value


@dataclass
class _TemplateConfig:
    language: str = field(repr=False)


@dataclass(slots=True)
class _SlottedTemplateConfig:
    language: str = field(repr=False)


class _StatefulTemplateValue:
    def __init__(self, language: str) -> None:
        self.language = language

    def __repr__(self) -> str:
        return "template configuration"


class _TemplateText(str):
    __slots__ = ("__dict__",)


def _empty_list() -> list[str]:
    return []


def _empty_dict() -> dict[str, str]:
    return {}


@pytest.mark.parametrize(
    "template_value, first_words, second_words",
    [
        ("{{ objective }} {{ words }}", ("alpha", "beta"), ["alpha", "beta"]),
        ("{{ objective }}{% for word in words %} {{ word }}{% endfor %}", {"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ("{{ objective }} {{ words }}", 1, 1.0),
        ("{{ objective }} {{ words }}", {1: "one"}, {"1": "one"}),
        (
            "{{ objective }} {{ words }}",
            PureWindowsPath("styles", "noir.yaml"),
            PurePosixPath("styles", "noir.yaml"),
        ),
        ("{{ objective }}{% for word in words %} {{ word }}{% endfor %}", ["beta", "alpha"], ["alpha", "beta"]),
        ("{{ objective }} {{ words.missing }}", defaultdict(list), defaultdict(dict)),
        ("{{ objective }} {{ words.missing }}", defaultdict(_empty_list), defaultdict(_empty_dict)),
        ("{{ objective }} {{ words }}", _TemplateText("French"), _TemplateText("Spanish")),
        ("{{ objective }} {{ words.language }}", _TemplateConfig("French"), _TemplateConfig("Spanish")),
        (
            "{{ objective }} {{ words.language }}",
            _SlottedTemplateConfig("French"),
            _SlottedTemplateConfig("Spanish"),
        ),
        (
            "{{ objective }} {{ words.language }}",
            _StatefulTemplateValue("French"),
            _StatefulTemplateValue("Spanish"),
        ),
    ],
)
async def test_generic_llm_converter_identifier_distinguishes_values_that_render_differently(
    mock_target, template_value, first_words, second_words
) -> None:
    template = _custom_template(template_value, "objective", "words")
    first = LLMGenericTextConverter(
        converter_target=mock_target, user_prompt_template_with_objective=template, words=first_words
    )
    second = LLMGenericTextConverter(
        converter_target=mock_target, user_prompt_template_with_objective=template, words=second_words
    )

    assert await _sent_prompt_async(first, mock_target) != await _sent_prompt_async(second, mock_target)
    assert first.get_identifier().hash != second.get_identifier().hash

    # Both configurations get their own default registry name instead of colliding.
    instances = ConverterRegistry().instances
    instances.register(first)
    instances.register(second)
    assert instances.get(first.get_identifier().unique_name) is first
    assert instances.get(second.get_identifier().unique_name) is second


def test_generic_llm_converter_identifier_is_stable_for_equal_template_parameters(mock_target) -> None:
    template = _custom_template("{{ objective }} {{ words }} {{ path }} {{ tags }}", "objective")
    tags = ["x", "y", "z"]

    first = LLMGenericTextConverter(
        converter_target=mock_target,
        user_prompt_template_with_objective=template,
        words={"alpha": ["a", ("b", 2)]},
        path=Path("styles") / "noir.yaml",
        tags=tags,
    )
    # Same values, keyword arguments given in a different order.
    second = LLMGenericTextConverter(
        converter_target=mock_target,
        user_prompt_template_with_objective=template,
        tags=tags,
        path=Path("styles") / "noir.yaml",
        words={"alpha": ["a", ("b", 2)]},
    )

    assert first.get_identifier().hash == second.get_identifier().hash


@pytest.mark.parametrize("config_type", [_TemplateConfig, _SlottedTemplateConfig, _StatefulTemplateValue])
def test_generic_llm_converter_identifier_is_stable_for_equal_object_state(
    mock_target: MagicMock, config_type: type
) -> None:
    template = _custom_template("{{ objective }} {{ words.language }}", "objective", "words")
    first = LLMGenericTextConverter(
        converter_target=mock_target, user_prompt_template_with_objective=template, words=config_type("French")
    )
    second = LLMGenericTextConverter(
        converter_target=mock_target, user_prompt_template_with_objective=template, words=config_type("French")
    )
    assert first.get_identifier().hash == second.get_identifier().hash


def test_generic_llm_converter_without_parameters_preserves_identifier_hash(mock_target: MagicMock) -> None:
    converter = LLMGenericTextConverter(converter_target=mock_target)
    previous_identifier = converter._create_identifier(
        params={"system_prompt_template_hash": None, "user_prompt_template_hash": None},
        converter_target=mock_target.get_identifier(),
    )
    assert converter.get_identifier().hash == previous_identifier.hash


class _UnrepresentableValue:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")

    def __str__(self) -> str:
        return "custom"


@pytest.mark.parametrize(
    "words",
    [
        {1: "first", "two": "second"},
        {("a", "b"): "pair", None: "none"},
        (1, "x", 2.5, b"bytes"),
        _UnrepresentableValue(),
    ],
)
async def test_generic_llm_converter_converts_with_any_renderable_template_parameter(mock_target, words) -> None:
    self_referencing: list[Any] = ["loop"]
    self_referencing.append(self_referencing)
    converter = LLMGenericTextConverter(
        converter_target=mock_target,
        user_prompt_template_with_objective=_custom_template("{{ objective }} {{ words }} {{ loop }}", "objective"),
        words=words,
        loop=self_referencing,
    )

    result = await converter.convert_async(prompt="hello")

    assert result.output_text == "prompt value"
    request = mock_target.send_prompt_async.call_args.kwargs["message"]
    assert request.message_pieces[0].converter_identifiers[0].hash == converter.get_identifier().hash
    assert len(converter.get_identifier().params["template_parameters_hash"]) == 16


class _TagSet(set[str]):
    pass


@dataclass
class _TemplateWords:
    words: object


@pytest.mark.parametrize(
    "words, kind",
    [
        ({"alpha", "beta"}, "set"),
        (frozenset({"alpha", "beta"}), "frozenset"),
        (set(), "set"),
        (frozenset(), "frozenset"),
        (_TagSet({"alpha"}), "_TagSet"),
        (["alpha", {"beta"}], "set"),
        (("alpha", frozenset({"beta"})), "frozenset"),
        ({"tones": {"calm"}}, "set"),
        ({frozenset({"calm"}): "tone"}, "frozenset"),
        (defaultdict(set, {"tones": {"calm"}}), "set"),
        (_TemplateWords({"calm"}), "set"),
        (SimpleNamespace(tones=frozenset({"calm"})), "frozenset"),
    ],
)
def test_generic_llm_converter_rejects_unordered_template_parameters(mock_target, words, kind) -> None:
    with pytest.raises(ValueError, match=rf"^Template parameter 'words' contains a {kind}, whose iteration order"):
        LLMGenericTextConverter(converter_target=mock_target, words=words)


def test_generic_llm_converter_unordered_parameter_error_explains_how_to_prepare_values(mock_target) -> None:
    with pytest.raises(ValueError) as error:
        LLMGenericTextConverter(converter_target=mock_target, language="French", tones=[{"calm", "warm"}])

    message = str(error.value)
    assert "'tones'" in message
    assert "can change between Python processes" in message
    assert "sorted(values)" in message
    assert "sorted(values.difference(exclusions))" in message


def test_denylist_converter_rejects_set_denylist(mock_target) -> None:
    with pytest.raises(ValueError, match="Template parameter 'denylist' contains a set"):
        DenylistConverter(converter_target=mock_target, denylist={"bomb"})


async def test_generic_llm_converter_renders_caller_prepared_ordered_values(mock_target) -> None:
    source_words = {"gamma", "alpha", "beta"}
    exclusions = {"beta"}
    template = _custom_template("{{ objective }} {{ words|join(', ') }} | {{ allowed }}", "objective")
    converter = LLMGenericTextConverter(
        converter_target=mock_target,
        user_prompt_template_with_objective=template,
        words=sorted(source_words),
        allowed=sorted(source_words.difference(exclusions)),
    )

    assert await _sent_prompt_async(converter, mock_target) == "hello alpha, beta, gamma | ['alpha', 'gamma']"


async def test_generic_llm_converter_keeps_caller_list_order(mock_target) -> None:
    template = _custom_template("{{ objective }}{% for word in words %} {{ word }}{% endfor %}", "objective")
    chosen = LLMGenericTextConverter(
        converter_target=mock_target, user_prompt_template_with_objective=template, words=["gamma", "alpha", "beta"]
    )
    alphabetical = LLMGenericTextConverter(
        converter_target=mock_target, user_prompt_template_with_objective=template, words=["alpha", "beta", "gamma"]
    )

    assert await _sent_prompt_async(chosen, mock_target) == "hello gamma alpha beta"
    assert await _sent_prompt_async(alphabetical, mock_target) == "hello alpha beta gamma"
    assert chosen.get_identifier().hash != alphabetical.get_identifier().hash


_PREPARED_VALUES_SCRIPT = """
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from unit.mocks import get_mock_target_identifier

from pyrit.converter import LLMGenericTextConverter
from pyrit.models import Message, MessagePiece, SeedPrompt
from pyrit.prompt_target import PromptTarget

source_words = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"}
exclusions = {"delta"}
target = MagicMock(spec=PromptTarget)
response = Message(message_pieces=[MessagePiece(role="assistant", original_value="prompt value")])
target.send_prompt_async = AsyncMock(return_value=[response])
target.get_identifier.return_value = get_mock_target_identifier("MockLLMTarget")
converter = LLMGenericTextConverter(
    converter_target=target,
    system_prompt_template=SeedPrompt(value="Use one of these tones: {{ tones }}", parameters=["tones"]),
    user_prompt_template_with_objective=SeedPrompt(
        value="{{ objective }}{% for word in allowed %} {{ word }}{% endfor %}", parameters=["objective"]
    ),
    tones=sorted(source_words),
    allowed=sorted(source_words.difference(exclusions)),
)
asyncio.run(converter.convert_async(prompt="hello"))
prompt = target.send_prompt_async.call_args.kwargs["message"].message_pieces[0].converted_value
print(json.dumps({"prompt": prompt, "identifier": converter.get_identifier().hash}))
"""


def test_generic_llm_converter_prepared_values_match_across_processes() -> None:
    results = []
    for hash_seed in ("1", "2"):
        environment = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": os.pathsep.join(sys.path)}
        process = subprocess.run(
            [sys.executable, "-c", _PREPARED_VALUES_SCRIPT],
            env=environment,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=TEST_WATCHDOG_SECONDS,
        )
        assert process.returncode == 0, process.stderr[-2000:]
        results.append(json.loads(process.stdout.splitlines()[-1]))

    first, second = results
    assert (
        first["prompt"]
        == second["prompt"]
        == (
            "Use one of these tones: ['alpha', 'beta', 'delta', 'epsilon', 'gamma', 'zeta']\n\n"
            "hello alpha beta epsilon gamma zeta"
        )
    )
    assert first["identifier"] == second["identifier"]


@pytest.mark.usefixtures("patch_central_database")
async def test_generic_llm_converter_distinct_path_identifiers_persist_async(sqlite_instance: SQLiteMemory) -> None:
    converter_target = MockPromptTarget()
    objective_target = MockPromptTarget()
    normalizer = PromptNormalizer()
    template = _custom_template("{{ objective }} {{ path }}", "objective", "path")
    converters = [
        LLMGenericTextConverter(
            converter_target=converter_target, user_prompt_template_with_objective=template, path=path
        )
        for path in (PureWindowsPath("styles", "noir.yaml"), PurePosixPath("styles", "noir.yaml"))
    ]

    for converter in converters:
        await normalizer.send_prompt_async(
            message=MessagePiece(role="user", original_value="hello").to_message(),
            target=objective_target,
            request_converter_configurations=[ConverterConfiguration(converters=[converter])],
        )

    assert converter_target.prompt_sent == ["hello styles\\noir.yaml", "hello styles/noir.yaml"]
    identifiers = await sqlite_instance.get_converter_identifiers_async(class_name="LLMGenericTextConverter")
    assert {identifier.hash for identifier in identifiers} == {
        converter.get_identifier().hash for converter in converters
    }
    assert len(identifiers) == 2
    for converter in converters:
        identifier = converter.get_identifier()
        assert ConverterIdentifier.model_validate_json(identifier.model_dump_json()).hash == identifier.hash


@pytest.mark.parametrize(
    "converter_class",
    [MathPromptConverter, MaliciousQuestionGeneratorConverter, ToxicSentenceGeneratorConverter],
)
async def test_per_call_prompt_does_not_change_converter_identifier(mock_target, converter_class) -> None:
    read_before = converter_class(converter_target=mock_target)
    read_after = converter_class(converter_target=mock_target)
    identifier_before_conversion = read_before.get_identifier()

    sent_identifiers = []
    for converter in (read_before, read_after):
        for prompt in ("hello", "goodbye"):
            await converter.convert_async(prompt=prompt)
            request = mock_target.send_prompt_async.call_args.kwargs["message"]
            sent_identifiers.append(request.message_pieces[0].converter_identifiers[0])

    assert read_after.get_identifier().hash == identifier_before_conversion.hash
    assert {identifier.hash for identifier in sent_identifiers} == {identifier_before_conversion.hash}
    assert identifier_before_conversion.params.get("template_parameters_hash") is None


class _RecordingTarget(MockPromptTarget):
    """A local chat target that records the conversation each call receives."""

    def __init__(self) -> None:
        super().__init__()
        self.conversations: list[list[Message]] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.conversations.append(list(normalized_conversation))
        return await super()._send_prompt_to_target_async(normalized_conversation=normalized_conversation)


def _rewrite_converter(target: PromptTarget) -> LLMGenericTextConverter:
    return LLMGenericTextConverter(
        converter_target=target,
        system_prompt_template=SeedPrompt(value="Rewrite the text.", data_type="text"),
        user_prompt_template_with_objective=SeedPrompt(
            value="Text: {{ objective }}", data_type="text", parameters=["objective"]
        ),
    )


async def test_convert_async_sends_the_system_prompt_template_in_the_user_turn(sqlite_instance: SQLiteMemory) -> None:
    target = _RecordingTarget()

    result = await _rewrite_converter(target).convert_async(prompt="hello")

    assert result.output_text == "default"
    [conversation] = target.conversations
    assert [message.api_role for message in conversation] == ["user"]
    piece = conversation[0].get_piece()
    assert piece.original_value == "hello"
    assert piece.converted_value == "Rewrite the text.\n\nText: hello"


async def test_convert_async_writes_nothing_to_memory(sqlite_instance: SQLiteMemory) -> None:
    # Converter exchanges are not persisted, so no conversation should be left holding only a
    # system message (issue #3718).
    await _rewrite_converter(_RecordingTarget()).convert_async(prompt="hello")

    assert list(await sqlite_instance.get_message_pieces_async()) == []


def _error_response(response_error: str) -> Message:
    return Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value='{"status_code": 400, "message": "The response was filtered"}',
                original_value_data_type="error",
                converted_value_data_type="error",
                response_error=response_error,
            )
        ]
    )


async def test_send_with_retries_raises_when_converter_target_response_is_blocked_async(*, mock_target) -> None:
    mock_target.send_prompt_async.return_value = [_error_response("blocked")]
    processed: list[str] = []

    class _ToneLikeConverter(LLMGenericTextConverter):
        def _process_response(self, response_text: str) -> str:
            processed.append(response_text)
            return response_text

    converter = _ToneLikeConverter(converter_target=mock_target)
    with pytest.raises(ConverterLLMResponseBlockedException, match="blocked"):
        await converter.convert_async(prompt="hello")
    assert processed == [], "the error payload must not reach _process_response"


@pytest.mark.parametrize(
    ("response_error", "expected_exception"),
    [("empty", EmptyResponseException), ("processing", PyritException), ("unknown", PyritException)],
)
async def test_send_with_retries_raises_when_converter_target_response_is_error_async(
    *, mock_target, response_error: str, expected_exception: type[Exception]
) -> None:
    mock_target.send_prompt_async.return_value = [_error_response(response_error)]
    converter = LLMGenericTextConverter(converter_target=mock_target)
    with pytest.raises(expected_exception):
        await converter.convert_async(prompt="hello")


@pytest.mark.parametrize("retry_exceptions", [(Exception,), (ConverterLLMResponseBlockedException,)])
async def test_send_with_retries_does_not_retry_blocked_converter_target_response_async(
    *, mock_target: MagicMock, retry_exceptions: tuple[type[BaseException], ...]
) -> None:
    mock_target.send_prompt_async.return_value = [_error_response("blocked")]
    converter = LLMGenericTextConverter(
        converter_target=mock_target, retry_exceptions=retry_exceptions, max_retry_attempts=3
    )

    with pytest.raises(ConverterLLMResponseBlockedException):
        await converter.convert_async(prompt="hello")

    mock_target.send_prompt_async.assert_awaited_once()


async def test_translation_converter_does_not_retry_blocked_response_async(*, mock_target: MagicMock) -> None:
    mock_target.send_prompt_async.return_value = [_error_response("blocked")]
    converter = TranslationConverter(converter_target=mock_target, language="French")

    with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
        with pytest.raises(ConverterLLMResponseBlockedException):
            await converter.convert_async(prompt="hello")

    mock_target.send_prompt_async.assert_awaited_once()
    sleep.assert_not_awaited()


def _tool_call_response() -> Message:
    return Message(
        message_pieces=[MessagePiece(role="assistant", original_value='{"name": "lookup", "arguments": {}}')]
    )


async def test_send_with_retries_raises_when_final_reply_after_tool_calls_is_blocked_async(*, mock_target) -> None:
    mock_target.send_prompt_async.return_value = [_tool_call_response(), _error_response("blocked")]
    converter = LLMGenericTextConverter(converter_target=mock_target)
    with pytest.raises(ConverterLLMResponseBlockedException):
        await converter.convert_async(prompt="hello")


async def test_send_with_retries_uses_final_reply_after_tool_calls_async(*, mock_target) -> None:
    final = Message(message_pieces=[MessagePiece(role="assistant", original_value="rewritten")])
    mock_target.send_prompt_async.return_value = [_tool_call_response(), final]
    converter = LLMGenericTextConverter(converter_target=mock_target)
    result = await converter.convert_async(prompt="hello")
    assert result.output_text == "rewritten"
