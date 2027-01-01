# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import hashlib
import json
import re
from pathlib import Path

import yaml

from pyrit.common.path import CONVERTER_SEED_PROMPT_PATH
from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class ColloquialWordswapConverter(Converter):
    """
    Converts text by replacing words with regional colloquial alternatives.

    Supports loading substitutions from YAML files (e.g., Singaporean, Filipino, Indian)
    or accepting a custom substitution dictionary. Defaults to Singaporean substitutions.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(
        self,
        *,
        deterministic: bool = False,
        custom_substitutions: dict[str, list[str]] | None = None,
        wordswap_path: Path | None = None,
    ) -> None:
        """
        Initialize the converter with optional deterministic mode and substitutions source.

        Args:
            deterministic (bool): If True, use the first substitution for each wordswap.
                If False, randomly choose a substitution for each wordswap. Defaults to False.
            custom_substitutions (dict[str, list[str]] | None): A dictionary of custom substitutions
                to override the defaults. Defaults to None.
            wordswap_path (Path | None): Path to a YAML file containing word substitutions.
                Can be a filename within the built-in colloquial_wordswaps directory (e.g., "filipino.yaml")
                or an absolute path to a custom YAML file. Defaults to None (uses singaporean.yaml).

        Raises:
            ValueError: If both custom_substitutions and wordswap_path are provided,
                if the YAML file has an invalid format, or if a substitution key is not a single word
                or two keys differ only in case.
            FileNotFoundError: If the specified wordswap YAML file does not exist.
        """
        if custom_substitutions is not None and wordswap_path is not None:
            raise ValueError("Provide either custom_substitutions or wordswap_path, not both.")

        self._wordswap_path = str(wordswap_path) if wordswap_path is not None else None
        self._colloquial_substitutions: dict[str, list[str]]

        self._has_custom_substitutions = custom_substitutions is not None and len(custom_substitutions) > 0
        if custom_substitutions is not None and len(custom_substitutions) > 0:
            self._colloquial_substitutions = self._normalize_keys(custom_substitutions, source="custom_substitutions")
        else:
            wordswap_directory = CONVERTER_SEED_PROMPT_PATH / "colloquial_wordswaps"

            if wordswap_path is not None:
                file_path = Path(wordswap_path)
                if not file_path.is_absolute():
                    file_path = wordswap_directory / wordswap_path
            else:
                file_path = wordswap_directory / "singaporean.yaml"

            if not file_path.exists():
                raise FileNotFoundError(f"Colloquial wordswap file not found: {file_path}")

            try:
                with file_path.open("r", encoding="utf-8") as f:
                    data = safe_load_yaml(f)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML format in wordswap file: {file_path}") from exc

            if not isinstance(data, dict):
                raise ValueError("Wordswap YAML must be a dict[str, list[str]] mapping words to substitutions.")

            for key, value in data.items():
                if not isinstance(key, str) or not isinstance(value, list) or len(value) == 0:
                    raise ValueError(
                        f"Invalid entry in wordswap YAML: key={key!r}. "
                        "Each key must be a string and each value a non-empty list of strings."
                    )

            self._colloquial_substitutions = self._normalize_keys(data, source="wordswap YAML")

        self._deterministic = deterministic

    @staticmethod
    def _normalize_keys(substitutions: dict[str, list[str]], *, source: str) -> dict[str, list[str]]:
        """
        Key the substitutions by lowercase word.

        ``convert_async`` looks up each ``\\w+`` token in lowercase, so an uppercase key or one that is
        not a single word would never match.

        Args:
            substitutions (dict[str, list[str]]): The substitutions to normalize.
            source (str): Where the substitutions came from, used in error messages.

        Returns:
            dict[str, list[str]]: The substitutions keyed by lowercase word.

        Raises:
            ValueError: If a key is not a single word or two keys differ only in case.
        """
        normalized: dict[str, list[str]] = {}
        for key, value in substitutions.items():
            # "İ" lowercases to "i" plus a combining dot, which \w does not match, so allow that pair.
            if not isinstance(key, str) or not re.fullmatch(r"\w+", key.lower().replace("i\u0307", "i")):
                raise ValueError(
                    f"{source} keys must be a single word of letters, digits, or underscores, got {key!r}."
                )
            lower_key = key.lower()
            if lower_key in normalized:
                raise ValueError(f"{source} has more than one key for {lower_key!r}.")
            normalized[lower_key] = list(value)
        return normalized

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with colloquial wordswap parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        # A wordswap file is identified by its path; custom substitutions are identified by their content.
        substitutions_hash = None
        if self._has_custom_substitutions:
            substitutions_str = json.dumps(self._colloquial_substitutions, sort_keys=True)
            substitutions_hash = hashlib.sha256(substitutions_str.encode("utf-8")).hexdigest()[:16]

        return self._create_identifier(
            params={
                "deterministic": self._deterministic,
                "wordswap_path": self._wordswap_path,
                "substitution_keys": sorted(self._colloquial_substitutions.keys()),
                "custom_substitutions_hash": substitutions_hash,
                "line_break_version": 1,
            }
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt by replacing words with regional colloquial alternatives.

        Args:
            prompt (str): The input text prompt to be converted.
            input_type (PromptDataType): The type of the input prompt. Defaults to "text".

        Returns:
            ConverterResult: The result containing the converted prompt.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        rng = self._get_random_generator(stream="word-substitutions")

        def substitute(match: re.Match[str]) -> str:
            word = match.group(0)
            lower_word = word.lower()
            if lower_word not in self._colloquial_substitutions:
                # If word not in substitutions, keep it as is
                return word
            if self._deterministic:
                # Use the first substitution for deterministic mode
                return self._colloquial_substitutions[lower_word][0]
            # Randomly select a substitution for each wordswap
            return rng.choice(self._colloquial_substitutions[lower_word])

        # Replace whole words in place so adjoining punctuation stays attached
        swapped = re.sub(r"\w+", substitute, prompt)
        # Collapse spacing within each line, but keep the line breaks
        final_prompt = "\n".join(" ".join(line.split()) for line in swapped.splitlines()).strip()

        return ConverterResult(output_text=final_prompt, output_type="text")
