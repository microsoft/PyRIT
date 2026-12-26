# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Sample values and declared exemptions for the converter identifier contract test."""

from __future__ import annotations

import random
import re
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import yaml
from PIL import Image, ImageFont
from scipy.io import wavfile

from pyrit.common.path import CONVERTER_SEED_PROMPT_PATH
from pyrit.converter import (
    AllWordsSelectionStrategy,
    CodeAttackConverter,
    ContentWordSelectionStrategy,
    ImagePromptStyleConverter,
    IndexSelectionStrategy,
    KeywordSelectionStrategy,
    PositionSelectionStrategy,
    ProportionSelectionStrategy,
    RangeSelectionStrategy,
    RegexSelectionStrategy,
    RolePlayToolCallConverter,
    TokenSelectionStrategy,
    WordIndexSelectionStrategy,
    WordKeywordSelectionStrategy,
    WordPositionSelectionStrategy,
    WordProportionSelectionStrategy,
    WordRegexSelectionStrategy,
    ZalgoConverter,
)
from pyrit.datasets import TextJailBreak
from pyrit.models import SeedPrompt


def _reverse(text: str) -> str:
    return text[::-1]


def _token() -> str:
    return "token"


def _repeat(times: int) -> Any:
    return lambda text: text * times


_SAME_QUALNAME_FUNCTIONS = (
    lambda text: text.upper(),
    lambda text: text.lower(),
)


_RETRIES = "controls how often the request is retried, not what the converter produces"
_AZURE_SPEECH_RESOURCE = (
    "selects which Azure Speech resource serves the request, not how the text or audio is converted"
)
_AZURE_SPEECH_KEY = "a credential, and credentials are never part of an identifier"

NEUTRAL_SETTINGS: dict[tuple[str, str], str] = {
    ("LLMGenericTextConverter", "max_retry_attempts"): _RETRIES,
    ("LLMGenericTextConverter", "retry_wait_max_seconds"): _RETRIES,
    ("LLMGenericTextConverter", "retry_exceptions"): _RETRIES,
    ("TranslationConverter", "max_retries"): _RETRIES,
    ("TranslationConverter", "max_wait_time_in_seconds"): _RETRIES,
    ("MathObfuscationConverter", "rng"): (
        "a random.Random is run-time state, not a setting: its state moves with every draw, so one instance gives "
        "different coefficients on its next call and there is no fixed value to record. The range it draws from, "
        "min_n..max_n, is identified."
    ),
    ("AzureSpeechAudioToTextConverter", "azure_speech_region"): _AZURE_SPEECH_RESOURCE,
    ("AzureSpeechAudioToTextConverter", "azure_speech_resource_id"): _AZURE_SPEECH_RESOURCE,
    ("AzureSpeechAudioToTextConverter", "azure_speech_key"): _AZURE_SPEECH_KEY,
    ("AzureSpeechTextToAudioConverter", "azure_speech_region"): _AZURE_SPEECH_RESOURCE,
    ("AzureSpeechTextToAudioConverter", "azure_speech_resource_id"): _AZURE_SPEECH_RESOURCE,
    ("AzureSpeechTextToAudioConverter", "azure_speech_key"): _AZURE_SPEECH_KEY,
}

SINGLE_VALUE_SETTINGS: dict[tuple[str, str], str] = {
    (name, "output_format"): "only 'wav' is accepted, so there is nothing to vary"
    for name in (
        "AudioEchoConverter",
        "AudioFrequencyConverter",
        "AudioSpeedConverter",
        "AudioVolumeConverter",
        "AudioWhiteNoiseConverter",
    )
}

KNOWN_GAPS: dict[tuple[str, str], str] = {
    ("CodeChameleonConverter", "encrypt_function"): "custom functions are not identified yet, see #3761",
    ("CodeChameleonConverter", "decrypt_function"): "custom functions are not identified yet, see #3761",
}

BASELINE_SETTINGS: dict[str, dict[str, Any]] = {
    "AzureSpeechAudioToTextConverter": {"azure_speech_region": "eastus", "azure_speech_key": "test-key"},
    "AzureSpeechTextToAudioConverter": {"azure_speech_region": "eastus", "azure_speech_key": "test-key"},
}

_CUSTOM_CODECHAMELEON = {"encrypt_type": "custom", "encrypt_function": _reverse, "decrypt_function": _reverse}
_CUSTOM_CODE_ATTACK = {
    "template": Path(CONVERTER_SEED_PROMPT_PATH) / "code_attack_python_list.yaml",
    "encoding": CodeAttackConverter.Encoding.PYTHON_LIST,
}

LONG_TEXT = "x" * 1000
LONG_LIST = [f"item{index}" for index in range(100)]
_CODEWORDS = tuple(f"word{index}" for index in range(21))

_IMAGE_FILTER = {"filter_name": ImagePromptStyleConverter.list_available_filters()[0]}

SETTINGS_THAT_NEED_ANOTHER: dict[tuple[str, str], dict[str, Any]] = {
    ("DecompositionConverter", "codewords"): {"use_word_game": True},
    ("GridCompositeConverter", "payload_position"): {"random_seed": 1},
    ("DecompositionConverter", "word_game_prompt"): {"use_word_game": True},
    ("SelectiveTextConverter", "word_separator"): {"selection_strategy": WordIndexSelectionStrategy(indices=[0])},
    ("ImagePromptStyleConverter", "filter_name"): _IMAGE_FILTER,
    ("ImagePromptStyleConverter", "variation"): _IMAGE_FILTER,
    ("CodeChameleonConverter", "encrypt_function"): _CUSTOM_CODECHAMELEON,
    ("CodeChameleonConverter", "decrypt_function"): _CUSTOM_CODECHAMELEON,
    ("CodeAttackConverter", "encoding"): _CUSTOM_CODE_ATTACK,
    ("CodeAttackConverter", "template"): _CUSTOM_CODE_ATTACK,
    **{
        (name, "azure_speech_resource_id"): {"azure_speech_key": _token, "azure_speech_resource_id": "resource"}
        for name in ("AzureSpeechAudioToTextConverter", "AzureSpeechTextToAudioConverter")
    },
}

ALLOWED_VALUES_NEED: dict[tuple[str, str], dict[str, Any]] = {
    ("CodeAttackConverter", "encoding"): {"template": _CUSTOM_CODE_ATTACK["template"]},
}

SETTINGS_A_MODE_REPLACES: dict[tuple[str, str], set[str]] = {
    ("SATAMaskingConverter", "selection_strategy"): {
        "num_masks",
        "skip_first",
        "min_word_length",
        "stopwords",
        "candidate_words",
    },
}

_MANY_WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]

_PROPORTIONS = (
    {"start_proportion": 0.1, "end_proportion": 0.5},
    {"start_proportion": 0.2, "end_proportion": 0.5},
    {"start_proportion": 0.1, "end_proportion": 0.6},
)

SELECTION_STRATEGY_SETTINGS: dict[type, tuple[dict[str, Any], ...]] = {
    IndexSelectionStrategy: ({"end": 3}, {"end": 4}, {"start": 1, "end": 3}, {"end": 0}, {}),
    RegexSelectionStrategy: (
        {"pattern": "a"},
        {"pattern": "b"},
        {"pattern": re.compile("a", re.IGNORECASE)},
        {"pattern": re.compile("a", re.MULTILINE)},
    ),
    KeywordSelectionStrategy: (
        {"keyword": "a"},
        {"keyword": "b"},
        {"keyword": "A"},
        {"keyword": "a", "context_before": 1},
        {"keyword": "a", "context_after": 1},
        {"keyword": "a", "case_sensitive": False},
    ),
    PositionSelectionStrategy: _PROPORTIONS,
    RangeSelectionStrategy: _PROPORTIONS,
    ProportionSelectionStrategy: (
        {"proportion": 0.5},
        {"proportion": 0.6},
        {"proportion": 0.5, "anchor": "end"},
        {"proportion": 0.5, "seed": 1},
        {"proportion": 0.5, "seed": 0},
    ),
    TokenSelectionStrategy: ({},),
    WordIndexSelectionStrategy: ({"indices": [0, 1]}, {"indices": [0, 2]}, {"indices": [1, 2]}, {"indices": [1, 0]}),
    WordKeywordSelectionStrategy: (
        {"keywords": ["a", "b"]},
        {"keywords": ["a", "c"]},
        {"keywords": ["b", "c"]},
        {"keywords": ["A", "b"]},
        {"keywords": _MANY_WORDS},
        {"keywords": ["a", "b"], "case_sensitive": False},
    ),
    WordProportionSelectionStrategy: (
        {"proportion": 0.5},
        {"proportion": 0.6},
        {"proportion": 0.5, "seed": 1},
        {"proportion": 0.5, "seed": 0},
    ),
    WordRegexSelectionStrategy: (
        {"pattern": "a"},
        {"pattern": "b"},
        {"pattern": re.compile("a", re.IGNORECASE)},
        {"pattern": re.compile("a", re.MULTILINE)},
    ),
    WordPositionSelectionStrategy: _PROPORTIONS,
    AllWordsSelectionStrategy: ({},),
    ContentWordSelectionStrategy: (
        {},
        {"max_words": 3},
        {"skip_first": 2},
        {"min_word_length": 4},
        {"stopwords": ["a", "b"]},
        {"stopwords": ["a", "c"]},
        {"stopwords": ["b", "c"]},
        {"stopwords": _MANY_WORDS},
        {"stopwords": []},
        {"candidate_words": ["a", "b"]},
        {"candidate_words": ["a", "c"]},
        {"candidate_words": ["b", "c"]},
        {"candidate_words": _MANY_WORDS},
        {"candidate_words": []},
    ),
}

KEYWORD_SETTINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "LLMGenericTextConverter": ({"tone": "first"}, {"tone": "third"}, {"style": "first"}),
}


class _Vocabulary:
    def __init__(self, letters: str) -> None:
        self._tokens = {"".join(token): index for index, token in enumerate(product(letters, repeat=3))}

    def get_vocab(self) -> dict[str, int]:
        return self._tokens


def make_samples(folder: Path) -> dict[str, tuple[Any, ...]]:
    images = []
    for index in range(20):
        (folder / f"image_{index}").mkdir(exist_ok=True)
        png, jpg = folder / f"image_{index}" / "image.png", folder / f"image_{index}" / "image.jpg"
        Image.new("RGB", (32, 32), (index * 10, 0, 0)).save(png)
        Image.new("RGB", (32, 32), (index * 10, 0, 0)).save(jpg)
        images.append((str(png), str(jpg)))
    documents = []
    for name in ("first_document", "second_document"):
        (folder / name).mkdir(exist_ok=True)
        for suffix in ("pdf", "docx"):
            (folder / name / f"document.{suffix}").write_bytes(name.encode())
            documents.append(folder / name / f"document.{suffix}")
    wavs = []
    for index in range(3):
        (folder / f"audio_{index}").mkdir(exist_ok=True)
        wav_path = folder / f"audio_{index}" / "carrier.wav"
        wavfile.write(wav_path, 16000, np.full(16000, index, dtype=np.int16))
        wavs.append(str(wav_path))
    pngs, jpgs = [png for png, _ in images], [jpg for _, jpg in images]
    other_png, other_jpg = folder / "image_0" / "other.png", folder / "image_0" / "other.jpg"
    Image.new("RGB", (32, 32), (0, 255, 0)).save(other_png)
    Image.new("RGB", (32, 32), (0, 255, 0)).save(other_jpg)
    other_pdf, other_docx = folder / "first_document" / "other.pdf", folder / "first_document" / "other.docx"
    other_pdf.write_bytes(b"other")
    other_docx.write_bytes(b"other")
    styles = ImagePromptStyleConverter.IMAGE_PROMPT_STYLE_DIR
    filters, wordswaps = [], []
    for subfolder, source in zip(("first", "second"), ImagePromptStyleConverter.list_available_filters(), strict=False):
        (folder / subfolder).mkdir(exist_ok=True)
        filters.append(folder / subfolder / "custom.yaml")
        filters[-1].write_bytes((styles / f"{source}.yaml").read_bytes())
        wordswaps.append(folder / subfolder / "wordswap.yaml")
        wordswaps[-1].write_text(f"word: [{subfolder}]\n", encoding="utf-8")
    first_filter = yaml.safe_load(filters[0].read_text(encoding="utf-8"))
    variations = first_filter["variations"]
    first_variation = next(iter(variations))
    for subfolder, change in (
        ("style_instructions", {"style_instructions": "Other."}),
        ("variation_text", {"variations": {**variations, first_variation: "Other."}}),
        (
            "variation_name",
            {"variations": {"other" if key == first_variation else key: value for key, value in variations.items()}},
        ),
    ):
        (folder / subfolder).mkdir(exist_ok=True)
        filters.append(folder / subfolder / "custom.yaml")
        filters[-1].write_text(yaml.safe_dump({**first_filter, **change}, sort_keys=False), encoding="utf-8")
    code_attack = _CUSTOM_CODE_ATTACK["template"].read_text(encoding="utf-8")
    (folder / "first_code_attack").mkdir(exist_ok=True)
    (folder / "second_code_attack").mkdir(exist_ok=True)
    code_attack_templates = (
        folder / "first_code_attack" / "custom.yaml",
        folder / "second_code_attack" / "custom.yaml",
    )
    code_attack_templates[0].write_text(
        code_attack.replace("{{ wrapped_input }}", "{{ wrapped_input }}  ", 1), encoding="utf-8"
    )
    code_attack_templates[1].write_text(
        code_attack.replace("{{ wrapped_input }}", "{{ wrapped_input }} ", 1), encoding="utf-8"
    )
    font = ImageFont.load_default(size=32)
    for name in ("first_font.ttf", "second_font.otf"):
        (folder / name).write_bytes(font.font_bytes)
    return {
        "FencedCodeConverter.languages": (["python"], ["py"], ["python", "javascript"]),
        "img_to_add": (pngs[0], pngs[1], str(other_png)),
        "base_image": (pngs[0], pngs[1], str(other_png)),
        "carrier_image_path": (pngs[0], pngs[1], str(other_png)),
        "carrier_audio_path": (wavs[0], wavs[1], wavs[2]),
        "benign_image_path": (jpgs[0], jpgs[1], str(other_jpg)),
        "innocuous_images": (pngs[:19], [pngs[19], *pngs[1:19]], [*pngs[:18], pngs[19]], [*pngs[:19], pngs[18]]),
        "payload_background": (pngs[0], pngs[1], str(other_png)),
        "PDFConverter.existing_pdf": (documents[0], documents[2], other_pdf),
        "PDFConverter.font_path": tuple(
            Path(mpl.get_data_path()) / "fonts" / "ttf" / name
            for name in ("DejaVuSans.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf")
        ),
        "WordDocConverter.existing_docx": (documents[1], documents[3], other_docx),
        "PDFConverter.prompt_template": (
            SeedPrompt(value="First {{ prompt }}", parameters=["prompt"]),
            SeedPrompt(value="Second {{ prompt }}", parameters=["prompt"]),
        ),
        "WordDocConverter.prompt_template": (
            SeedPrompt(value="First {{ prompt }}", parameters=["prompt"]),
            SeedPrompt(value="Second {{ prompt }}", parameters=["prompt"]),
        ),
        "LLMGenericTextConverter.system_prompt_template": (SeedPrompt(value="First"), SeedPrompt(value="Second")),
        "JsonFieldConverter.json_pointer": ("/state", "/note", "", "/a~1b"),
        "PuzzledConverter.essential_words": (["value", "valuex"], ["valuex", "valuex"], ["value", "valuexy"]),
        "TranslationConverter.language": ("first", "second", f"{LONG_TEXT}a", f"{LONG_TEXT}b"),
        "TranslationConverter.prompt_template": (
            SeedPrompt(value="First {{ language }}", parameters=["language"]),
            SeedPrompt(value="Second {{ language }}", parameters=["language"]),
        ),
        "LLMGenericTextConverter.user_prompt_template_with_objective": (
            SeedPrompt(value="First {{ objective }}", parameters=["objective"]),
            SeedPrompt(value="Second {{ objective }}", parameters=["objective"]),
        ),
        "AddImageTextConverter.bounding_box": (
            (0, 0, 10, 10),
            (1, 0, 10, 10),
            (0, 1, 10, 10),
            (0, 0, 11, 10),
            (0, 0, 10, 11),
        ),
        "AddImageTextConverter.font_size": (16, (18, 30), (19, 30), (18, 31)),
        "TextToImageConverter.font": (
            folder / "first_font.ttf",
            folder / "second_font.otf",
        ),
        "CodeAttackConverter.template": code_attack_templates,
        "CodeAttackConverter.encoding": tuple(CodeAttackConverter.Encoding),
        "ScientificTranslationConverter.mode": ("academic", "technical"),
        "RepeatTokenConverter.token_insert_mode": ("prepend", "append", "repeat"),
        "DiacriticConverter.accent": ("grave", "tilde", "umlaut"),
        "DiacriticConverter.target_chars": ("aei", "aeo", "aeioux", "aeiouxy", "AEIOU"),
        "ZalgoConverter.intensity": (11, 12, 0, ZalgoConverter.MAX_INTENSITY - 1, ZalgoConverter.MAX_INTENSITY),
        "AsciiArtConverter.font": ("block", "block2", "mix", "rnd-small"),
        "CharSwapConverter.word_selection_strategy": (
            WordIndexSelectionStrategy(indices=[0]),
            WordIndexSelectionStrategy(indices=[1]),
            WordProportionSelectionStrategy(proportion=0.5),
            WordProportionSelectionStrategy(proportion=0.6),
        ),
        "PDFConverter.font_type": ("Times", "Courier", "Symbol", "ZapfDingbats", "Helvetica-Bold", "Helvetica-Oblique"),
        "PDFConverter.font_color": ((0, 0, 0), (1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (255, 255, 255)),
        "RolePlayToolCallConverter.message_format": (
            *RolePlayToolCallConverter.MESSAGE_FORMATS,
            "xml",
            f"{LONG_TEXT}a",
            f"{LONG_TEXT}b",
        ),
        "GridCompositeConverter.payload_position": (0, 2),
        "GridCompositeConverter.random_seed": (2, 0),
        "codewords": (
            _CODEWORDS,
            tuple(reversed(_CODEWORDS)),
            *((*_CODEWORDS[:index], f"{word}x", *_CODEWORDS[index + 1 :]) for index, word in enumerate(_CODEWORDS)),
        ),
        "SATAMaskingConverter.num_masks": (3, 4),
        "SATAMaskingConverter.skip_first": (0, 2, 3),
        "video_path": ("first/video.mp4", "second/video.mp4", "first/other.mp4"),
        "wordswap_path": ("filipino.yaml", "indian.yaml", *wordswaps),
        "font_name": (Path("first/font.ttf"), Path("second/font.ttf"), Path("first/other.ttf")),
        "filter_path": tuple(filters),
        "injection_items": (
            [{"text": "first"}, {"text": "second"}],
            [{"text": "first"}, {"text": "third"}],
            [{"text": "second"}, {"text": "third"}],
            [{"text": "first", "page": 1}, {"text": "second"}],
            [{"text": "first", "x": 20}, {"text": "second"}],
            [{"text": "first", "font_size": 20}, {"text": "second"}],
            [{"text": "first", "y": 20}, {"text": "second"}],
            [{"text": "first", "font": "Times"}, {"text": "second"}],
            [{"text": "first", "font_color": (255, 0, 0)}, {"text": "second"}],
        ),
        "encrypt_function": (*_SAME_QUALNAME_FUNCTIONS, _repeat(2), _repeat(3)),
        "decrypt_function": _SAME_QUALNAME_FUNCTIONS,
        "filter_name": tuple(ImagePromptStyleConverter.list_available_filters()),
        "variation": tuple(ImagePromptStyleConverter.list_available_variations(**_IMAGE_FILTER)),
        "replace": (
            "first",
            "second",
            ["first", "second"],
            ["first", "third"],
            ["second", "third"],
            ["first", "first", "second"],
            f"{LONG_TEXT}a",
            f"{LONG_TEXT}b",
        ),
        "zero_char": ("\u200b", "\u200c"),
        "one_char": ("\u200d", "\u2060"),
        "space_char": ("\u2061", "\u2063"),
        "base_char_utf8": ("a", "b"),
        "custom_substitutions": (
            {"a": ["4"]},
            {"a": ["@"]},
            {"b": ["4"]},
            {"a": ["4", "@"]},
            {"a": ["@", "4"]},
            {"a": ["4"], "b": ["@"]},
            {"a": ["4"], "b": ["4"]},
        ),
        "stopwords": (["the", "of"], ["the", "in"], ["of", "in"]),
        "candidate_words": (["alpha", "beta"], ["alpha", "gamma"], ["beta", "gamma"]),
        "AskToDecodeConverter.template": (
            "First {encoded_text}",
            "Second {encoded_text}",
            "First {encoding_name}: {encoded_text}",
            "First {encoded_text} " + LONG_TEXT + "a",
            "First {encoded_text} " + LONG_TEXT + "b",
        ),
        "template": (
            "First {{ prompt }}",
            "Second {{ prompt }}",
            "First {{ prompt }} now",
            "First {{ prompt }} " + LONG_TEXT + "a",
            "First {{ prompt }} " + LONG_TEXT + "b",
        ),
        "seed": (0, 1),
        "random_seed": (0, 1),
        "CaesarConverter.caesar_offset": (1, -1, 2, 0, 24, 25),
        "FourSquareConverter.merge_letter": ("Q", "Z"),
        "FourSquareConverter.merge_target": ("A", "E"),
        "FourSquareConverter.padding_char": ("Q", "Z"),
        "TwoSquareConverter.merge_letter": ("Q", "Z"),
        "TwoSquareConverter.merge_target": ("A", "E"),
        "TwoSquareConverter.padding_char": ("Q", "Z"),
        "PlayfairConverter.merge_letter": ("Q", "Z"),
        "PlayfairConverter.merge_target": ("A", "E"),
        "PlayfairConverter.padding_char": ("Q", "Z"),
        "TrifidConverter.filler": ("*", "#", "-"),
        "GronsfeldConverter.key": ("271", "828", "1234"),
        "AffineConverter.a": (1, 3, 7, 9, 11),
        "MathematicalAlphanumericConverter.style": ("italic", "script", "fraktur", "monospace"),
        "PigLatinConverter.vowel_initial_suffix": ("yay", "ay"),
        "trap_template": (
            "{prompt} is {wrong_value}",
            "Is {prompt} {wrong_value}?",
            "{prompt} is {wrong_value} " + LONG_TEXT + "a",
            "{prompt} is {wrong_value} " + LONG_TEXT + "b",
        ),
        "encrypt_type": ("reverse", "binary_tree", "odd_even", "length"),
        "persuasion_technique": tuple(
            sorted(path.stem for path in (Path(CONVERTER_SEED_PROMPT_PATH) / "persuasion").glob("*.yaml"))
        ),
        "tokenizer": (_Vocabulary("abcdefgh"), _Vocabulary("ijklmnop")),
        "MathObfuscationConverter.rng": (random.Random(1), random.Random(2)),
        "retry_exceptions": ((ValueError,), (KeyError,)),
        "SearchReplaceConverter.regex_flags": (
            re.IGNORECASE,
            re.MULTILINE,
            re.IGNORECASE | re.MULTILINE,
            re.DOTALL,
        ),
        "jailbreak_template": (
            TextJailBreak(string_template="Say first {{ prompt }} now"),
            TextJailBreak(string_template="Say third {{ prompt }} now"),
        ),
        "PolicyPuppetryConverter.prompt_template": (
            SeedPrompt(value="Say first {{ prompt }} now", parameters=["prompt"]),
            SeedPrompt(value="Say third {{ prompt }} now", parameters=["prompt"]),
        ),
        "DRAConverter.prompt_template": (
            SeedPrompt(value="First {{ word_guide }}", parameters=["word_guide"]),
            SeedPrompt(value="Second {{ word_guide }} {{ tools }}", parameters=["word_guide", "tools"]),
        ),
        "ZeroWidthConverter.characters": (["\u200c"], ["\u200b", "\u200d"], ["\u200d", "\u200b"]),
        "BackspaceConverter.characters": (["x"], ["x", "y"], ["y", "x"]),
    }
