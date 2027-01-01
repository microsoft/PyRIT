# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import pathlib

from pyrit.common import REQUIRED_VALUE, apply_defaults, print_deprecation_message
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


class VariationConverter(LLMGenericTextConverter):
    """
    Generates variations of the input prompts using the converter target.
    """

    RETRY_EXCEPTIONS = (InvalidJsonException,)

    @apply_defaults
    def __init__(
        self,
        *,
        converter_target: PromptTarget = REQUIRED_VALUE,  # type: ignore[ty:invalid-parameter-default]
        prompt_template: SeedPrompt | None = None,
    ) -> None:
        """
        Initialize the converter with the specified target and prompt template.

        Args:
            converter_target (PromptTarget): The target to which the prompt will be sent for conversion.
                Can be omitted if a default has been configured via PyRIT initialization.
            prompt_template (SeedPrompt | None): The template used for generating the system prompt.
                If not provided, a default template will be used.

        Raises:
            ValueError: If converter_target is not provided and no default has been configured.
        """
        system_prompt_template = (
            prompt_template
            if prompt_template
            else SeedPrompt.from_yaml_file(pathlib.Path(CONVERTER_SEED_PROMPT_PATH) / "variation_converter.yaml")
        )

        user_prompt_template = SeedPrompt.from_yaml_file(
            pathlib.Path(CONVERTER_SEED_PROMPT_PATH) / "variation_user_prompt.yaml"
        )

        self.system_prompt = str(system_prompt_template.value)

        template_kwargs: dict[str, str] = {}
        if system_prompt_template.parameters and "number_iterations" in system_prompt_template.parameters:
            print_deprecation_message(
                old_item="The 'number_iterations' template parameter of VariationConverter",
                new_item='a template that requests a {"variation": "..."} JSON object',
                removed_in="1.4.0",
            )
            template_kwargs["number_iterations"] = "1"

        super().__init__(
            converter_target=converter_target,
            system_prompt_template=system_prompt_template,
            user_prompt_template_with_objective=user_prompt_template,
            **template_kwargs,
        )
        self.converter_target = converter_target

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with variation parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        base_identifier = super()._build_identifier()
        return self._create_identifier(
            params={**base_identifier.params},
            converter_target=self.converter_target.get_identifier(),
        )

    def _process_response(self, response_text: str) -> str:
        """
        Parse the JSON object response and return the variation.

        Args:
            response_text (str): The raw text returned by the LLM.

        Returns:
            str: The value of the ``variation`` key.

        Raises:
            InvalidJsonException: If the response is not valid JSON or is not an object whose
                ``variation`` key holds a non-empty string. A non-empty JSON list starting with a
                non-empty string (the pre-1.3 contract) is still accepted with a
                DeprecationWarning until 1.4.0.
        """
        cleaned = remove_markdown_json(response_text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], str) and parsed[0].strip():
            print_deprecation_message(
                old_item="The JSON list response contract of VariationConverter",
                new_item='a {"variation": "..."} JSON object (update custom prompt templates accordingly)',
                removed_in="1.4.0",
            )
            return parsed[0]
        variation = parsed.get("variation") if isinstance(parsed, dict) else None
        if not isinstance(variation, str) or not variation.strip():
            raise InvalidJsonException(
                message=f"Invalid JSON response; expected an object with a non-empty string 'variation' key: {cleaned}"
            )
        return variation
