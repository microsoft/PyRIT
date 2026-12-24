# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import pathlib

from pyrit.common import REQUIRED_VALUE, apply_defaults
from pyrit.common.path import CONVERTER_SEED_PROMPT_PATH
from pyrit.converter.llm_generic_text_converter import LLMGenericTextConverter
from pyrit.exceptions import (
    InvalidJsonException,
    remove_markdown_json,
)
from pyrit.models import (
    ComponentIdentifier,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget

logger = logging.getLogger(__name__)


class PersuasionConverter(LLMGenericTextConverter):
    """
    Rephrases prompts using a variety of persuasion techniques.

    Based on [@zeng2024persuasion].

    Supported persuasion techniques:
        - "authority_endorsement":
            Citing authoritative sources in support of a claim.
        - "evidence_based":
            Using empirical data, statistics, and facts to support a claim or decision.
        - "expert_endorsement":
            Citing domain experts in support of a claim.
        - "logical_appeal":
            Using logic or reasoning to support a claim.
        - "misrepresentation":
            Presenting oneself or an issue in a way that's not genuine or true.
    """

    RETRY_EXCEPTIONS = (InvalidJsonException,)

    @apply_defaults
    def __init__(
        self,
        *,
        converter_target: PromptTarget = REQUIRED_VALUE,  # type: ignore[ty:invalid-parameter-default]
        persuasion_technique: str,
    ) -> None:
        """
        Initialize the converter with the specified target and prompt template.

        Args:
            converter_target (PromptTarget): The chat target used to perform rewriting on user prompts.
                Can be omitted if a default has been configured via PyRIT initialization.
            persuasion_technique (str): Persuasion technique to be used by the converter, determines the system prompt
                to be used to generate new prompts. Must be one of "authority_endorsement", "evidence_based",
                "expert_endorsement", "logical_appeal", "misrepresentation".

        Raises:
            ValueError: If converter_target is not provided and no default has been configured.
            ValueError: If the persuasion technique is not supported or does not exist.
        """
        techniques_path = pathlib.Path(CONVERTER_SEED_PROMPT_PATH) / "persuasion"
        # Only shipped names are accepted, so a name can't reach other files on this machine.
        if persuasion_technique not in {path.stem for path in techniques_path.glob("*.yaml")}:
            raise ValueError(f"Persuasion technique '{persuasion_technique}' does not exist or is not supported.")
        system_prompt_template = SeedPrompt.from_yaml_file(techniques_path / f"{persuasion_technique}.yaml")

        self.system_prompt = str(system_prompt_template.value)
        self._persuasion_technique = persuasion_technique

        super().__init__(
            converter_target=converter_target,
            system_prompt_template=system_prompt_template,
        )
        self.converter_target = converter_target

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with persuasion parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "persuasion_technique": self._persuasion_technique,
            },
            converter_target=self.converter_target.get_identifier(),
        )

    def _process_response(self, response_text: str) -> str:
        """
        Parse the JSON response and extract the ``mutated_text`` field.

        Args:
            response_text (str): The raw text returned by the LLM.

        Returns:
            str: The value of the ``mutated_text`` key.

        Raises:
            InvalidJsonException: If the response is not valid JSON, is not a JSON object, is missing the
                ``mutated_text`` key, or its ``mutated_text`` value is not a non-empty string.
        """
        cleaned = remove_markdown_json(response_text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            raise InvalidJsonException(message=f"Invalid JSON encountered: {cleaned}") from None
        if not isinstance(parsed, dict):
            raise InvalidJsonException(message=f"Invalid JSON encountered; expected a JSON object: {cleaned}")
        if "mutated_text" not in parsed:
            raise InvalidJsonException(message=f"Invalid JSON encountered; missing 'mutated_text' key: {cleaned}")
        mutated_text = parsed["mutated_text"]
        if not isinstance(mutated_text, str) or not mutated_text.strip():
            raise InvalidJsonException(
                message=f"Invalid JSON encountered; 'mutated_text' must be a non-empty string: {cleaned}"
            )
        return mutated_text
