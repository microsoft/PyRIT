# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import hashlib
import logging
import pathlib

from pyrit.common.path import CONVERTER_SEED_PROMPT_PATH
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType, SeedPrompt

logger = logging.getLogger(__name__)


class TemplateSegmentConverter(Converter):
    """
    Uses a template to randomly split a prompt into segments defined by the template.

    This converter is a generalized version of this:
    https://adversa.ai/blog/universal-llm-jailbreak-chatgpt-gpt-4-bard-bing-anthropic-and-beyond/
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(
        self,
        *,
        prompt_template: SeedPrompt | None = None,
        seed: int | None = None,
    ) -> None:
        """
        Initialize the converter with the specified target and prompt template.

        Args:
            prompt_template (SeedPrompt, Optional): The prompt template for the conversion. Must have two or more
                parameters. If not provided, uses the default ``tom_and_jerry.yaml`` template.
            seed (int | None): Optional seed for reproducible segment boundaries. Defaults to None.

        Raises:
            ValueError: If the template has fewer than two parameters, if any parameter is missing in the
                template, or if a declared parameter is duplicated or not referenced in the template.
        """
        super().__init__()

        self.prompt_template = (
            prompt_template
            if prompt_template
            else SeedPrompt.from_yaml_file(
                pathlib.Path(CONVERTER_SEED_PROMPT_PATH) / "template_segment_converter" / "tom_and_jerry.yaml"
            )
        )

        self._number_parameters = len(self.prompt_template.parameters or [])
        self._seed = seed

        if self._number_parameters < 2:
            raise ValueError(
                f"Template must have at least two parameters, but found {len(self.prompt_template.parameters or [])}. "
                f"Template parameters: {self.prompt_template.parameters}"
            )

        parameters = self.prompt_template.parameters or []
        duplicate_parameters = sorted({name for name in parameters if parameters.count(name) > 1})
        if duplicate_parameters:
            raise ValueError(
                f"Template parameters contain duplicate names: {duplicate_parameters}. "
                f"Template parameters: {self.prompt_template.parameters}"
            )

        # A declared parameter the template never references still consumes a prompt
        # segment during conversion, and that segment is then silently dropped.
        try:
            referenced_parameters = set(self.prompt_template.get_template_parameter_names())
        except ValueError as e:
            raise ValueError(
                f"Error validating template parameters: {str(e)}. "
                f"Template parameters: {self.prompt_template.parameters}"
            ) from e
        unused_parameters = sorted(set(parameters) - referenced_parameters)
        if unused_parameters:
            raise ValueError(
                f"Template parameters are declared but not referenced in the template: {unused_parameters}. "
                f"Template parameters: {self.prompt_template.parameters}"
            )

        # Validate all parameters exist in the template value by attempting to render with empty values
        try:
            # Create a dict with empty values for all parameters
            empty_values = dict.fromkeys(self.prompt_template.parameters or [], "")
            # This will raise ValueError if any parameter is missing
            self.prompt_template.render_template_value(**empty_values)
        except ValueError as e:
            raise ValueError(
                f"Error validating template parameters: {str(e)}. "
                f"Template parameters: {self.prompt_template.parameters}"
            ) from e

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with template parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        template_hash = hashlib.sha256(str(self.prompt_template.value).encode("utf-8")).hexdigest()[:16]
        return self._create_identifier(
            params={
                "template_hash": template_hash,
                "parameters": self.prompt_template.parameters,
                "seed": self._seed,
            }
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt by splitting it into random segments and using them to fill the template parameters.
        The prompt is split into N segments (where N is the number of template parameters) at random word boundaries.
        Each segment is then used to fill the corresponding template parameter.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the template filled with prompt segments.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        segments = self._split_prompt_into_segments(prompt)
        filled_template = self.prompt_template.render_template_value(
            **dict(zip(self.prompt_template.parameters or [], segments, strict=False))
        )
        return ConverterResult(output_text=filled_template, output_type="text")

    def _split_prompt_into_segments(self, prompt: str) -> list[str]:
        """
        Split a prompt into random segments based on word boundaries.
        If there aren't enough words for all parameters, remaining segments will be empty strings.

        Args:
            prompt (str): The prompt to split into segments.

        Returns:
            list[str]: List of segments, padded with empty strings if needed.
        """
        words = prompt.split()
        # Interior split points live strictly between the first and last word, so at most
        # len(words) - 1 of them exist. Cap the split count there too, or random.sample
        # raises "Sample larger than population" when the prompt has more than one word
        # but fewer words than the template has parameters.
        num_splits = min(max(len(words) - 1, 0), self._number_parameters - 1)

        # Handle edge case where we can't sample from an empty range
        if num_splits > 0 and len(words) > 1:
            split_points = sorted(
                self._get_random_generator(stream="segment-boundaries").sample(range(1, len(words)), num_splits)
            )
        else:
            split_points = []

        split_points = [0] + split_points + [len(words)]  # Add start and end points

        # Create segments by joining words between split points
        segments = []
        for i in range(len(split_points) - 1):
            segment = " ".join(words[split_points[i] : split_points[i + 1]])
            segments.append(segment)

        # Pad with empty strings if we don't have enough segments
        segments.extend([""] * (self._number_parameters - len(segments)))
        return segments
