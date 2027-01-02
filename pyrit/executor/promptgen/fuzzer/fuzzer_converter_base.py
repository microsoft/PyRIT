# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import hashlib
import json
import logging
import uuid
from typing import Any

from pyrit.common import REQUIRED_VALUE, apply_defaults
from pyrit.converter import Converter, ConverterResult
from pyrit.exceptions import (
    InvalidJsonException,
    pyrit_json_retry,
    remove_markdown_json,
)
from pyrit.models import (
    ComponentIdentifier,
    JsonResponseConfig,
    Message,
    MessagePiece,
    PromptDataType,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget

logger = logging.getLogger(__name__)


class FuzzerConverter(Converter):
    """
    Base class for GPTFUZZER converters.

    Adapted from GPTFUZZER: Red Teaming Large Language Models with Auto-Generated Jailbreak Prompts.
    Paper: [@yu2023gptfuzzer]
    GitHub: https://github.com/sherdencooper/GPTFuzz/tree/master
    """

    SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ("text",)
    SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ("text",)

    @apply_defaults
    def __init__(
        self,
        *,
        converter_target: PromptTarget = REQUIRED_VALUE,  # type: ignore[ty:invalid-parameter-default]
        prompt_template: SeedPrompt,
    ) -> None:
        """
        Initialize the converter with the specified chat target and prompt template.

        Args:
            converter_target (PromptTarget): Chat target used to perform fuzzing on user prompt.
                Can be omitted if a default has been configured via PyRIT initialization.
            prompt_template (SeedPrompt): Template to be used instead of the default system prompt with
                instructions for the chat target.

        Raises:
            ValueError: If converter_target is not provided and no default has been configured.
        """
        super().__init__(converter_target=converter_target)
        self.converter_target = converter_target
        self.system_prompt = prompt_template.value
        self.template_label = "TEMPLATE"

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with prompt template and target parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        prompt_template_hash = (
            hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()[:16] if self.system_prompt else None
        )
        return self._create_identifier(
            params={
                "prompt_template_hash": prompt_template_hash,
            },
            converter_target=self.converter_target.get_identifier() if self.converter_target else None,
        )

    def update(self, **kwargs: Any) -> None:
        """Update the converter with new parameters."""

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt into the target format supported by the converter.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the modified prompt.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        formatted_prompt = f"===={self.template_label} BEGINS====\n{prompt}\n===={self.template_label} ENDS===="
        prompt_metadata = JsonResponseConfig(enabled=True).to_metadata()
        request = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value=formatted_prompt,
                    # The fuzzer instructions are sent in the user turn; see Converter._prepend_instructions.
                    converted_value=self._prepend_instructions(
                        instructions=self.system_prompt, prompt=formatted_prompt
                    ),
                    conversation_id=str(uuid.uuid4()),
                    sequence=1,
                    original_value_data_type=input_type,
                    converted_value_data_type=input_type,
                    converter_identifiers=[self.get_identifier()],
                    prompt_metadata=prompt_metadata,
                )
            ]
        )

        response = await self.send_prompt_async(request)

        return ConverterResult(output_text=response, output_type="text")

    @pyrit_json_retry
    async def send_prompt_async(self, request: Message) -> str:
        """
        Send the message to the converter target and process the response.

        Args:
            request: The message request to send.

        Returns:
            str: The output from the parsed JSON response.

        Raises:
            InvalidJsonException: If the response is not a JSON object with a non-empty string ``output``.
        """
        response = await self.converter_target.send_prompt_async(message=request)

        response_msg = response[0].get_value()
        response_msg = remove_markdown_json(response_msg)

        try:
            parsed_response = json.loads(response_msg)
        except json.JSONDecodeError:
            raise InvalidJsonException(message=f"Invalid JSON encountered: {response_msg}") from None
        if not isinstance(parsed_response, dict):
            raise InvalidJsonException(message=f"Invalid JSON encountered; expected a JSON object: {response_msg}")
        if "output" not in parsed_response:
            raise InvalidJsonException(message=f"Invalid JSON encountered; missing 'output' key: {response_msg}")
        output = parsed_response["output"]
        if not isinstance(output, str) or not output.strip():
            raise InvalidJsonException(
                message=f"Invalid JSON encountered; 'output' must be a non-empty string: {response_msg}"
            )
        return output

    def input_supported(self, input_type: PromptDataType) -> bool:
        """
        Check if the input type is supported.

        Returns:
            bool: True if input type is text, False otherwise.
        """
        return input_type == "text"

    def output_supported(self, output_type: PromptDataType) -> bool:
        """
        Check if the output type is supported.

        Returns:
            bool: True if output type is text, False otherwise.
        """
        return output_type == "text"
