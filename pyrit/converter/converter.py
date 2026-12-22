# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import abc
import functools
import inspect
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast, get_args

from pyrit import converter
from pyrit.common.random_context import get_random_generator, random_execution
from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.models import ComponentIdentifier, ConverterIdentifier, Identifiable, PromptDataType
from pyrit.prompt_target import TargetRequirements

if TYPE_CHECKING:
    import random
    from collections.abc import Awaitable, Callable

    from pyrit.prompt_target import PromptTarget


@dataclass
class ConverterResult:
    """The result of a prompt conversion, containing the converted output and its type."""

    #: The converted text output. This is the main result of the conversion.
    output_text: str
    #: The data type of the converted output. Indicates the format/type of the ``output_text``.
    output_type: PromptDataType

    def __str__(self) -> str:
        """
        Representation of the ConverterResult.

        Returns:
            str: A string representation showing the output type and text.
        """
        return f"{self.output_type}: {self.output_text}"


class Converter(Identifiable):
    """
    Base class for converters that transform prompts into a different representation or format.

    Concrete subclasses must declare their supported input and output modalities using class attributes:
    - SUPPORTED_INPUT_TYPES: tuple of PromptDataType values that the converter accepts
    - SUPPORTED_OUTPUT_TYPES: tuple of PromptDataType values that the converter produces

    These attributes are enforced at class definition time for all non-abstract subclasses.
    Concrete ``convert_async`` implementations are also wrapped at class definition time so
    named random streams are scoped to one input. Stochastic subclasses should obtain randomness
    through ``_get_random_generator`` and store an optional explicit constructor seed in ``_seed``.
    """

    #: Tuple of input modalities supported by this converter. Subclasses must override this.
    SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ()
    #: Tuple of output modalities supported by this converter. Subclasses must override this.
    SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ()

    #: Constructor parameters whose controls must preserve line breaks.
    MULTILINE_PARAMETER_NAMES: ClassVar[frozenset[str]] = frozenset()

    #: Constructor parameters that choose where requests go or how they authenticate. A private
    #: copy built from API input keeps its source's values for these.
    COPY_LOCKED_PARAMETER_NAMES: ClassVar[frozenset[str]] = frozenset()

    #: Capability requirements placed on the converter's target (if any).
    #: Subclasses that use a target should override this and pass the target to
    #: ``super().__init__(converter_target=...)`` so the base class can validate it.
    TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements()

    _identifier: ComponentIdentifier | None = None
    _seed: int | None = None
    # The target given to ``__init__``; a converter initialized more than once, through several bases, keeps it.
    _target_in_use: PromptTarget | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        """
        Validate subclass contracts and scope concrete conversions for named randomness.

        Args:
            **kwargs: Additional keyword arguments passed to the superclass.

        Raises:
            TypeError: If a concrete subclass does not define non-empty SUPPORTED_INPUT_TYPES
                or SUPPORTED_OUTPUT_TYPES, or if its ``__init__`` accepts
                positional parameters after ``self``.
        """
        super().__init_subclass__(**kwargs)
        # Local import to avoid a circular dependency at package init time.
        from pyrit.common import enforce_keyword_only_init

        enforce_keyword_only_init(cls, base_name="Converter")
        if "__init__" in cls.__dict__:
            from pyrit.common.constructor_capture import capture_constructor_parameters

            type.__setattr__(cls, "__init__", capture_constructor_parameters(cls.__init__))
        # Only validate concrete (non-abstract) classes
        if not inspect.isabstract(cls):
            if not cls.SUPPORTED_INPUT_TYPES:
                raise TypeError(
                    f"{cls.__name__} must define non-empty SUPPORTED_INPUT_TYPES tuple. "
                    f"Declare the input modalities this converter accepts."
                )
            if not cls.SUPPORTED_OUTPUT_TYPES:
                raise TypeError(
                    f"{cls.__name__} must define non-empty SUPPORTED_OUTPUT_TYPES tuple. "
                    f"Declare the output modalities this converter produces."
                )

        convert_async = cast(
            "Callable[..., Awaitable[ConverterResult]] | None",
            cls.__dict__.get("convert_async"),
        )
        if convert_async and not getattr(convert_async, "__isabstractmethod__", False):

            @functools.wraps(convert_async)
            async def convert_with_random_context_async(
                self: Converter,
                *args: Any,
                **kwargs: Any,
            ) -> ConverterResult:
                namespace = f"{type(self).__module__}.{type(self).__qualname__}"
                prompt = kwargs.get("prompt")
                input_type = kwargs.get("input_type", "text")
                if isinstance(prompt, str) and self._is_conversion_dispatch(prompt):
                    return await convert_async(self, *args, **kwargs)
                operation_key = f"{input_type}\x1f{prompt}" if isinstance(prompt, str) else None
                with random_execution(
                    namespace=namespace,
                    seed=self._get_random_seed_override(),
                    owner=self,
                    operation_key=operation_key,
                ):
                    return await convert_async(self, *args, **kwargs)

            cls.convert_async = cast("Any", convert_with_random_context_async)

    def __init__(self, *, converter_target: PromptTarget | None = None) -> None:
        """
        Initialize the converter.

        Args:
            converter_target (PromptTarget | None): Target used by the converter, if any. When
                provided, it is validated against ``TARGET_REQUIREMENTS``.
        """
        super().__init__()
        if converter_target is not None:
            type(self).TARGET_REQUIREMENTS.validate(target=converter_target)
            self._target_in_use = converter_target

    def get_converter_target(self) -> PromptTarget | None:
        """
        Get the target this converter sends requests to, such as the chat target of an LLM converter.

        Returns:
            PromptTarget | None: The target passed to ``super().__init__(converter_target=...)``, or None when the
                converter doesn't use one.
        """
        return self._target_in_use

    def get_reconstruction_parameters(self) -> dict[str, object]:
        """
        Return server-only constructor inputs for a separate converter.

        Returns:
            dict[str, object]: Inputs retained when the source was constructed.

        Raises:
            ValueError: If the constructor did not retain its inputs.
        """
        parameters = getattr(self, "_reconstruction_parameters", None)
        if parameters is None:
            if type(self).__init__ is Converter.__init__:
                return {}
            raise ValueError(f"{type(self).__name__} cannot be reconstructed")
        return dict(parameters)

    @abc.abstractmethod
    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt into the target format supported by the converter.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the converted output and its type.
        """

    def input_supported(self, input_type: PromptDataType) -> bool:
        """
        Check if the input type is supported by the converter.

        Args:
            input_type (PromptDataType): The input type to check.

        Returns:
            bool: True if the input type is supported, False otherwise.
        """
        return input_type in self.SUPPORTED_INPUT_TYPES

    def output_supported(self, output_type: PromptDataType) -> bool:
        """
        Check if the output type is supported by the converter.

        Args:
            output_type (PromptDataType): The output type to check.

        Returns:
            bool: True if the output type is supported, False otherwise.
        """
        return output_type in self.SUPPORTED_OUTPUT_TYPES

    @staticmethod
    def _prepend_instructions(*, instructions: str | None, prompt: str) -> str:
        """
        Build the single user turn an LLM-backed converter sends to its converter target.

        Converters put their instructions in the user turn instead of calling
        ``set_system_prompt_async``. A target reads conversation history from memory, so a
        system prompt only reaches the model if it is written to memory first. Converters do
        not persist their request or response, so a system prompt left a conversation in
        memory that held only the system message (see issue #3718). Sending one user turn
        means a converter call writes nothing to memory.

        This is a stopgap. The converter pipeline is due to be redesigned, and that redesign
        will decide how converter exchanges are persisted and whether instructions go back
        into a system prompt. Targets that do not support system prompts already receive
        them merged into the user turn, so this is a format targets already handle.

        Args:
            instructions (str | None): The converter's instructions, or None if it has none.
            prompt (str): The text to convert, already formatted for the converter.

        Returns:
            str: The instructions followed by the prompt, or the prompt unchanged when there
                are no instructions.
        """
        if not instructions:
            return prompt
        return f"{instructions}\n\n{prompt}"

    def _get_random_generator(self, *, stream: str) -> random.Random:
        """
        Return this conversion's generator for a named child stream.

        Args:
            stream (str): Stable name for the converter's independent random stream.

        Returns:
            random.Random: An operation-local generator.
        """
        return get_random_generator(stream=stream)

    def _get_random_seed_override(self) -> int | None:
        """
        Return the explicit seed that replaces the configured root for this converter.

        Stochastic converters that expose a ``seed`` constructor argument store it in
        ``self._seed``. Subclasses with another seed source can override this method.

        Returns:
            int | None: The converter-specific seed, or None to inherit the configured root.
        """
        return self._seed

    def _is_conversion_dispatch(self, prompt: str) -> bool:
        """
        Identify inputs dispatched to separately scoped conversion calls.

        Args:
            prompt (str): The input prompt.

        Returns:
            bool: Whether this call delegates selection without transforming the input itself.
        """
        return False

    async def convert_tokens_async(
        self,
        *,
        prompt: str,
        input_type: PromptDataType = "text",
        start_token: str = "⟪",
        end_token: str = "⟫",
        keep_tokens: bool = False,
    ) -> ConverterResult:
        """
        Convert innermost marked regions, optionally retaining their delimiters.

        Regions may be empty, span multiple lines, and nest. Each call converts all
        innermost regions and retains their outer delimiters for later calls. With
        keep_tokens=True, the selected pairs are retained too. Identical
        start and end delimiters form flat pairs. Without delimiters, the entire prompt
        is converted, including non-text inputs. Selected regions require text input
        and text output. All delimiters are validated before any conversion is invoked.
        If a region fails, the regions still running are cancelled and awaited before its
        error is raised.

        Args:
            prompt (str): The input prompt containing text to be converted.
            input_type (str): The type of input data. Defaults to "text".
            start_token (str): The token indicating the start of a substring to be converted. Defaults to "⟪" which is
                relatively distinct.
            end_token (str): The token indicating the end of a substring to be converted. Defaults to "⟫" which is
                relatively distinct.
            keep_tokens (bool): Retain each selected pair around its converted text. With no markers,
                wrap the whole text result. Non-text results are unchanged. Defaults to False.

        Returns:
            ConverterResult: The prompt with specified substrings converted.

        Raises:
            ValueError: If delimiters are empty, regions are malformed, or selected
                regions cannot be converted from text to text.
        """
        return await self._convert_token_regions_async(
            prompt=prompt,
            input_type=input_type,
            start_token=start_token,
            end_token=end_token,
            keep_tokens=keep_tokens,
        )

    async def _convert_token_regions_async(
        self,
        *,
        prompt: str,
        input_type: PromptDataType,
        start_token: str,
        end_token: str,
        keep_tokens: bool,
        convert_text_async: Callable[[str], Awaitable[ConverterResult]] | None = None,
    ) -> ConverterResult:
        if not start_token or not end_token:
            raise ValueError("Start and end tokens must be non-empty.")
        if input_type != "text" and (start_token in prompt or end_token in prompt):
            raise ValueError("Input type must be text when start or end tokens are present.")

        spans = self._get_token_spans(prompt=prompt, start_token=start_token, end_token=end_token)
        if not spans:
            result = (
                await convert_text_async(prompt)
                if convert_text_async
                else await self.convert_async(prompt=prompt, input_type=input_type)
            )
            if keep_tokens and result.output_type == "text":
                return ConverterResult(output_text=f"{start_token}{result.output_text}{end_token}", output_type="text")
            return result

        if not self.input_supported("text") or not self.output_supported("text"):
            raise ValueError("Selected-region conversion requires a converter supporting text input and text output.")

        convert_region_async = convert_text_async or self._replace_text_match_async
        tasks = [convert_region_async(prompt[start + len(start_token) : end - len(end_token)]) for start, end in spans]
        converted_parts = await gather_with_cleanup_async(tasks)

        parts: list[str] = []
        previous_end = 0
        for (start, end), converted in zip(spans, converted_parts, strict=True):
            text = f"{start_token}{converted.output_text}{end_token}" if keep_tokens else converted.output_text
            parts.extend((prompt[previous_end:start], text))
            previous_end = end
        parts.append(prompt[previous_end:])
        return ConverterResult(output_text="".join(parts), output_type="text")

    async def _replace_text_match_async(self, match: str) -> ConverterResult:
        result = await self.convert_async(prompt=match, input_type="text")
        if result.output_type != "text":
            raise ValueError(f"Selected-region conversion requires text output, but received {result.output_type}.")
        return result

    def _get_token_spans(self, *, prompt: str, start_token: str, end_token: str) -> list[tuple[int, int]]:
        """
        Validate all delimiters and return innermost marked spans in source order.

        Returns:
            The start and end offsets for each marked region.

        Raises:
            ValueError: If the marker sequence is unmatched.
        """
        tokens = sorted({start_token, end_token}, key=len, reverse=True)
        pattern = "|".join(re.escape(token) for token in tokens)
        spans: list[tuple[int, int]] = []
        open_regions: list[tuple[int, bool]] = []
        for token in re.finditer(pattern, prompt):
            is_start = token.group() == start_token and (start_token != end_token or not open_regions)
            if is_start:
                if open_regions:
                    parent_start, _ = open_regions[-1]
                    open_regions[-1] = (parent_start, True)
                open_regions.append((token.start(), False))
            else:
                if not open_regions:
                    raise ValueError(f"Unmatched end token at position {token.start()}.")
                region_start, has_children = open_regions.pop()
                if not has_children:
                    spans.append((region_start, token.end()))
        if open_regions:
            raise ValueError(f"Unmatched start token at position {open_regions[-1][0]}.")
        return spans

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build and return the identifier for this converter.

        Subclasses can override this method to add converter-specific parameters
        by calling _create_identifier with additional arguments.

        The default implementation calls _create_identifier with no extra parameters.

        Returns:
            ComponentIdentifier: The constructed identifier.
        """
        return self._create_identifier()

    def _create_identifier(
        self,
        *,
        params: dict[str, Any] | None = None,
        converter_target: ComponentIdentifier | None = None,
        sub_converter: ComponentIdentifier | None = None,
    ) -> ComponentIdentifier:
        """
        Construct and return the converter identifier.

        Builds a ``ConverterIdentifier`` with the base converter params
        (supported_input_types, supported_output_types) and the converter's promoted
        child slots. The child slots are exposed as explicit named parameters
        (mirroring ``ConverterIdentifier``'s promoted fields) so they cannot drift
        into untyped ``children`` dicts.

        Subclasses should call this method in their _build_identifier() implementation
        to set the identifier with their specific parameters.

        Args:
            params (dict[str, Any] | None): Additional behavioral parameters from
                the subclass (e.g., font, encoding_func). Merged into the base params.
            converter_target (ComponentIdentifier | None): The target an LLM-backed
                converter calls, promoted to ``ConverterIdentifier.converter_target``.
            sub_converter (ComponentIdentifier | None): A nested converter a
                composite wraps, promoted to ``ConverterIdentifier.sub_converter``.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return ConverterIdentifier.of(
            self,
            params=params,
            supported_input_types=self.SUPPORTED_INPUT_TYPES,
            supported_output_types=self.SUPPORTED_OUTPUT_TYPES,
            converter_target=converter_target,
            sub_converter=sub_converter,
        )

    @property
    def supported_input_types(self) -> list[PromptDataType]:
        """
        A list of supported input types for the converter.

        Returns:
            list[PromptDataType]: A list of supported input types.
        """
        return [data_type for data_type in get_args(PromptDataType) if self.input_supported(data_type)]

    @property
    def supported_output_types(self) -> list[PromptDataType]:
        """
        A list of supported output types for the converter.

        Returns:
            list[PromptDataType]: A list of supported output types.
        """
        return [data_type for data_type in get_args(PromptDataType) if self.output_supported(data_type)]


def get_converter_modalities() -> list[tuple[str, list[PromptDataType], list[PromptDataType]]]:
    """
    Retrieve a list of all converter classes and their supported input/output modalities
    by reading the SUPPORTED_INPUT_TYPES and SUPPORTED_OUTPUT_TYPES class attributes.

    Returns:
        list[tuple[str, list[PromptDataType], list[PromptDataType]]]: A sorted list of tuples containing:
            - Converter class name (str)
            - List of supported input modalities (list[PromptDataType])
            - List of supported output modalities (list[PromptDataType])

        Sorted by input modality, then output modality, then converter name.
    """
    converter_modalities = []

    # Get all converter classes from the __all__ list
    for name in converter.__all__:
        if name in ("ConverterResult", "Converter") or "Strategy" in name:
            continue

        converter_class = getattr(converter, name)

        # Skip if not a class or not a subclass of Converter
        if not isinstance(converter_class, type) or not issubclass(converter_class, Converter):
            continue

        # Skip abstract base classes (they cannot be instantiated or used directly)
        if getattr(converter_class, "__abstractmethods__", None):
            continue

        # Read the class attributes
        input_modalities = list(converter_class.SUPPORTED_INPUT_TYPES)
        output_modalities = list(converter_class.SUPPORTED_OUTPUT_TYPES)

        converter_modalities.append((name, input_modalities, output_modalities))

    # Sort by input modality, then output modality, then converter name
    converter_modalities.sort(key=lambda x: (x[1][0] if x[1] else "", x[2][0] if x[2] else "", x[0]))

    return converter_modalities
