# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import importlib
import json
import logging
import re
import warnings
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

from pyrit.common import default_values
from pyrit.exceptions import EmptyResponseException, pyrit_target_retry
from pyrit.models import ComponentIdentifier, Message, TokenUsage, construct_response_from_request
from pyrit.prompt_target.common.prompt_target import PromptTarget
from pyrit.prompt_target.common.target_capabilities import TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.utils import (
    build_empty_truncated_response,
    limit_requests_per_minute,
    set_reasoning_metadata,
    set_response_metadata,
    set_token_usage_metadata,
    warn_truncated_response,
)

if TYPE_CHECKING:
    from transformers import BatchEncoding

logger = logging.getLogger(__name__)

# A response template describes how a model writes its reasoning and its answer. Some tokenizers ship one. These
# are for models, by ``model_type``, that don't. See https://huggingface.co/docs/transformers/chat_response_parsing.
_DEFAULT_RESPONSE_TEMPLATES: dict[str, dict[str, Any]] = {
    "gpt_oss": {
        "start_anchor": "<|start|>assistant",
        "fields": {
            "reasoning_content": {
                # A recipient before or after the channel, such as " to=python", makes the message a tool call.
                "open_pattern": (
                    r"(?:<\|start\|>assistant)?(?<! to=[^<]*)<\|channel\|>analysis(?! to=)"
                    r"(?:[^<]|<\|constrain\|>)*<\|message\|>"
                ),
                "close": ["<|end|>", "<|return|>", "<|endoftext|>"],
            },
            "content": {
                "open_pattern": r"(?:<\|start\|>assistant)?<\|channel\|>final(?:[^<]|<\|constrain\|>)*<\|message\|>",
                "close": ["<|end|>", "<|return|>", "<|endoftext|>"],
            },
            # The parser drops text that no field takes, so this one takes the rest without its markup.
            "other": {
                "close_pattern": r"<\|(?:start\|>(?:assistant)?|channel\|>\w*|(?:message|end|return|endoftext)\|>)"
            },
        },
    },
}
# The names that response templates give the reasoning.
_REASONING_FIELDS = frozenset({"reasoning_content", "reasoning", "thinking"})

# The tags that models such as Qwen3, DeepSeek-R1 and Olmo 3 Think put around their reasoning.
_REASONING_START_TAG = "<think>"
_REASONING_END_TAG = "</think>"
# The block at the start of the assistant's turn, which is still open if the reply was cut off in it.
_REASONING_BLOCK = re.compile(rf"\s*{_REASONING_START_TAG}(.*?)(?:{_REASONING_END_TAG}|\Z)", re.DOTALL)


class HuggingFaceChatTarget(PromptTarget):
    """
    The HuggingFaceChatTarget interacts with HuggingFace models, specifically for conducting red teaming activities.
    Inherits from PromptTarget to comply with the current design standards.

    Generation is serialized across instances on a dedicated worker. Cancelling a queued send
    prevents it from generating; cancelling an active send waits for its generation to finish.

    Reasoning that the model writes before its answer is not part of the response text. It is kept in the
    response metadata, where ``ReasoningContentMetadata`` reads it. A response template tells the two apart:
    the ``response_template`` argument, else the tokenizer's own or, for gpt-oss, PyRIT's. Without one, a
    leading ``<think>`` block is the reasoning.
    """

    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=True,
            supports_system_prompt=True,
            supports_prefill=True,
        )
    )

    code_execution_parameter: ClassVar[str | None] = "trust_remote_code"
    server_fallback_parameters: ClassVar[Mapping[str, str | None]] = MappingProxyType({"hf_access_token": None})
    environment_backed_parameters: ClassVar[frozenset[str]] = frozenset({"hf_access_token"})
    not_saveable_reason: ClassVar[str | None] = (
        "It needs a Hugging Face token or model files on this server, and saved targets can hold neither yet."
    )

    # Class-level cache for model and tokenizer
    _cached_model: Any = None
    _cached_tokenizer: Any = None
    _cached_model_id: str | None = None
    _cached_load_options: tuple[Any, ...] | None = None

    # Instance attributes populated lazily by ``load_model_and_tokenizer_async``. Typed as
    # ``Any`` because the concrete model class comes from ``transformers`` factory methods
    # whose return types ty cannot statically resolve.
    model: Any

    # Class-level flag to enable or disable cache
    _cache_enabled = True

    # The worker shares the process lifetime of the model cache, not an individual target.
    _generation_executor: ClassVar[ThreadPoolExecutor] = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="pyrit-huggingface"
    )

    # Define the environment variable name for the Hugging Face token
    HUGGINGFACE_TOKEN_ENVIRONMENT_VARIABLE = "HUGGINGFACE_TOKEN"

    def __init__(
        self,
        *,
        model_id: str | None = None,
        model_path: str | None = None,
        hf_access_token: str | None = None,
        use_cuda: bool = False,
        tensor_format: str = "pt",
        necessary_files: list[str] | None = None,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        do_sample: bool | None = None,
        repetition_penalty: float | None = None,
        random_seed: int | None = None,
        skip_special_tokens: bool = True,
        response_template: dict[str, Any] | None = None,
        trust_remote_code: bool = False,
        device_map: str | None = None,
        torch_dtype: Any | None = None,
        attn_implementation: str | None = None,
        max_requests_per_minute: int | None = None,
        custom_configuration: TargetConfiguration | None = None,
    ) -> None:
        """
        Initialize the HuggingFaceChatTarget.

        Args:
            model_id (str | None): The Hugging Face model ID. Either model_id or model_path must be provided.
            model_path (str | None): Path to a local model. Either model_id or model_path must be provided.
            hf_access_token (str | None): Hugging Face access token for authentication.
            use_cuda (bool): Whether to use CUDA for GPU acceleration. Defaults to False.
            tensor_format (str): The tensor format. Defaults to "pt".
            necessary_files (list[str] | None): List of necessary model files to download.
            max_new_tokens (int): Maximum number of new tokens to generate. Defaults to 20.
            temperature (float): Sampling temperature. Defaults to 1.0.
            top_p (float): Nucleus sampling probability. Defaults to 1.0.
            top_k (int | None): Top-K sampling parameter. Only used when do_sample is True.
                Defaults to None (uses model default, typically 50).
            do_sample (bool | None): Whether to use sampling instead of greedy decoding. When None,
                sampling is automatically enabled if temperature, top_p, or top_k suggest
                non-greedy decoding. Defaults to None.
            repetition_penalty (float | None): Penalty for repeating tokens. Values > 1.0 discourage
                repetition. Defaults to None (uses model default, typically 1.0).
            random_seed (int | None): Random seed for deterministic generation. When set, calls
                torch.manual_seed() at construction time. Defaults to None.
            skip_special_tokens (bool): Whether to skip special tokens. A response template decides this
                instead, if there is one. Defaults to True.
            response_template (dict[str, Any] | None): A Transformers response template, which describes how the
                model writes its reasoning and its answer, to use instead of the tokenizer's. Name the reasoning
                field ``reasoning_content``. It needs a fast tokenizer. Defaults to None, which uses the
                tokenizer's, if it has one.
                See https://huggingface.co/docs/transformers/chat_response_parsing.
            trust_remote_code (bool): Whether to trust remote code execution. Defaults to False.
            device_map (str | None): Device mapping strategy passed to ``from_pretrained``. When set,
                model and input placement follow this mapping rather than ``use_cuda``, including
                models spread across GPUs or partly offloaded to CPU or disk.
            torch_dtype (Any | None): Torch data type for model weights.
            attn_implementation (str | None): Attention implementation type.
            max_requests_per_minute (int | None): The maximum number of requests per minute. Defaults to None.
            custom_configuration (TargetConfiguration | None): Override the default configuration for this target
                instance. Defaults to None.

        Raises:
            ValueError: If neither or both of `model_id` and `model_path` are provided, or if
                `response_template` is malformed.
            RuntimeError: If torch cannot be imported or if CUDA is requested but not available.
        """
        model_name = model_id if model_id else model_path if model_path else ""

        super().__init__(
            max_requests_per_minute=max_requests_per_minute,
            model_name=model_name,
            custom_configuration=custom_configuration,
        )

        if not model_id and not model_path:
            raise ValueError("Either `model_id` or `model_path` must be provided.")
        if model_id and model_path:
            raise ValueError("Provide only one of `model_id` or `model_path`, not both.")
        if response_template is not None:
            from transformers.utils.chat_parsing import ResponseParser

            # Building a parser checks the template, so a mistake in it is found before the model runs.
            ResponseParser(response_template, prefix="")

        self.model_id = model_id
        self.model_path = model_path
        self.use_cuda = use_cuda
        self.tensor_format = tensor_format
        self.trust_remote_code = trust_remote_code
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.attn_implementation = attn_implementation

        # Only get the Hugging Face token if a model ID is provided
        if model_id:
            self.huggingface_token = default_values.get_required_value(
                env_var_name=self.HUGGINGFACE_TOKEN_ENVIRONMENT_VARIABLE, passed_value=hf_access_token
            )
        else:
            self.huggingface_token = None

        try:
            import torch  # type: ignore[ty:import-not-found]
        except ModuleNotFoundError as e:
            raise RuntimeError("Could not import torch. You may need to install it via 'pip install pyrit[all]'") from e

        # Determine the device
        self.device = "cuda" if self.use_cuda and torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Set necessary files if provided, otherwise set to None to trigger general download
        self.necessary_files = necessary_files

        # Set the default parameters for the model generation
        self.max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._top_k = top_k
        self._do_sample = do_sample
        self._repetition_penalty = repetition_penalty
        self._random_seed = random_seed
        self.skip_special_tokens = skip_special_tokens
        self._response_template = response_template

        self._warn_if_sampling_params_without_do_sample()

        self._generation_params = self._build_generation_params()
        self._seed_rng()

        if self.use_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")

        self.load_model_and_tokenizer_task = asyncio.create_task(self.load_model_and_tokenizer_async())
        self._model_load_lock = asyncio.Lock()

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with HuggingFace chat-specific parameters.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        return self._create_identifier(
            params={
                "temperature": self._temperature,
                "top_p": self._top_p,
                "top_k": self._top_k,
                "do_sample": self._do_sample,
                "repetition_penalty": self._repetition_penalty,
                "random_seed": self._random_seed,
                "max_new_tokens": self.max_new_tokens,
                "skip_special_tokens": self.skip_special_tokens,
                "response_template": self._response_template,
                "use_cuda": self.use_cuda,
                "tensor_format": self.tensor_format,
                "trust_remote_code": self.trust_remote_code,
                "device_map": self.device_map,
                "torch_dtype": str(self.torch_dtype) if self.torch_dtype else None,
                "attn_implementation": self.attn_implementation,
                "reasoning_split_version": 1,
            },
        )

    def _load_from_path(self, path: str, **kwargs: Any) -> None:
        """
        Load the model and tokenizer from a given path.

        Args:
            path: The path to load the model and tokenizer from.
            **kwargs: Additional keyword arguments to pass to the model loader.
        """
        from transformers import (
            AutoModelForCausalLM,  # type: ignore[ty:possibly-missing-import]
            AutoTokenizer,  # type: ignore[ty:possibly-missing-import]
        )

        logger.info(f"Loading model and tokenizer from path: {path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=self.trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=self.trust_remote_code, **kwargs)

    def is_model_id_valid(self) -> bool:
        """
        Check if the HuggingFace model ID is valid.

        Returns:
            bool: True if valid, False otherwise.
        """
        from transformers import PretrainedConfig  # type: ignore[ty:possibly-missing-import]

        try:
            # Attempt to load the configuration of the model
            PretrainedConfig.from_pretrained(self.model_id or "")
            return True
        except Exception as e:
            logger.error(f"Invalid HuggingFace model ID {self.model_id}: {e}")
            return False

    async def load_model_and_tokenizer_async(self) -> None:
        """
        Load the model and tokenizer, download if necessary.

        Downloads the model to the HF_MODELS_DIR folder if it does not exist,
        then loads it from there.

        Raises:
            Exception: If the model loading fails.
        """
        try:
            # Determine the identifier for caching purposes
            model_identifier = self.model_path or self.model_id

            optional_model_kwargs = {
                key: value
                for key, value in {
                    "device_map": self.device_map,
                    "torch_dtype": self.torch_dtype,
                    "attn_implementation": self.attn_implementation,
                }.items()
                if value is not None
            }
            # Options that change the loaded weights or code, so a cached model only serves the same ones.
            load_options = (self.trust_remote_code, self.device_map, self.torch_dtype, self.attn_implementation)

            # Check if the model is already cached
            if (
                HuggingFaceChatTarget._cache_enabled
                and HuggingFaceChatTarget._cached_model_id == model_identifier
                and HuggingFaceChatTarget._cached_load_options == load_options
            ):
                logger.info(f"Using cached model and tokenizer for {model_identifier}.")
                self.model = HuggingFaceChatTarget._cached_model
                self.tokenizer = HuggingFaceChatTarget._cached_tokenizer
                return

            if self.model_path:
                # Load the tokenizer and model from the local directory. This imports `transformers`
                # and performs blocking disk I/O, so it is offloaded to a worker thread to keep the
                # event loop responsive.
                logger.info(f"Loading model from local path: {self.model_path}...")
                await asyncio.to_thread(self._load_from_path, self.model_path, **optional_model_kwargs)
            else:
                from pyrit.common.download_hf_model import download_specific_files_async

                # Define the default Hugging Face cache directory
                cache_dir = (
                    Path.home()
                    / ".cache"
                    / "huggingface"
                    / "hub"
                    / f"models--{(self.model_id or '').replace('/', '--')}"
                )

                if self.necessary_files is None:
                    # Download all files if no specific files are provided
                    logger.info(f"Downloading all files for {self.model_id}...")
                    await download_specific_files_async(
                        self.model_id or "",
                        None,
                        self.huggingface_token,
                        cache_dir,
                    )
                else:
                    # Download only the necessary files
                    logger.info(f"Downloading specific files for {self.model_id}...")
                    await download_specific_files_async(
                        self.model_id or "",
                        self.necessary_files,
                        self.huggingface_token,
                        Path(cache_dir),
                    )

                # Load the tokenizer and model from the downloaded local snapshot. This imports
                # `transformers` and performs blocking disk I/O, so it is offloaded to a worker
                # thread to keep the event loop responsive.
                logger.info(f"Loading model {self.model_id} from cache path: {cache_dir}...")
                await asyncio.to_thread(self._load_from_path, str(cache_dir), **optional_model_kwargs)

            # Move the model to the correct device. This can be a slow, blocking operation
            # (e.g., copying weights to a GPU), so it is offloaded to a worker thread as well.
            # A device_map has already placed the model, and moving it would undo that placement
            # (or raise, when some modules are offloaded to CPU or disk).
            if not self.device_map:
                self.model = await asyncio.to_thread(self.model.to, self.device)

            # Debug prints to check types
            logger.info(f"Model loaded: {type(self.model)}")
            logger.info(f"Tokenizer loaded: {type(self.tokenizer)}")

            # Cache the loaded model and tokenizer if caching is enabled
            if HuggingFaceChatTarget._cache_enabled:
                HuggingFaceChatTarget._cached_model = self.model
                HuggingFaceChatTarget._cached_tokenizer = self.tokenizer
                HuggingFaceChatTarget._cached_model_id = model_identifier
                HuggingFaceChatTarget._cached_load_options = load_options

            logger.info(f"Model {model_identifier} loaded successfully.")

        except Exception as e:
            logger.error(f"Error loading model {self.model_id}: {e}")
            raise

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Send a normalized prompt asynchronously to the HuggingFace model.

        Builds the full chat history (system, user, assistant turns) from the normalized
        conversation and passes it through the model's chat template.

        Args:
            normalized_conversation (list[Message]): The full conversation
                (history + current message) after running the normalization
                pipeline. The current message is the last element.

        Returns:
            list[Message]: A list containing the response object with generated text pieces.

        Raises:
            EmptyResponseException: If the model generates an empty response.
            asyncio.CancelledError: If the send is cancelled, after any active generation finishes.
        """
        await self._wait_for_model_and_tokenizer_async()

        request = normalized_conversation[-1].message_pieces[0]

        messages = self._build_chat_messages(normalized_conversation=normalized_conversation)

        logger.info(f"Sending the following messages to the HuggingFace model: {messages}")

        tokenized_chat = self._apply_chat_template(messages)
        input_ids = tokenized_chat["input_ids"]
        attention_mask = tokenized_chat["attention_mask"]

        logger.info(f"Tokenized chat: {input_ids}")

        try:
            # Record input length to extract only newly generated tokens
            input_length = input_ids.shape[-1]

            generate_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, **self._generation_params}

            logger.info("Generating response from model...")
            # Generation is a blocking forward pass that can run for minutes, so keep it off the event loop.
            generated_ids = await self._generate_async(generate_kwargs=generate_kwargs)

            logger.info(f"Generated IDs: {generated_ids}")

            generated_tokens = generated_ids[0][input_length:]

            reasoning, assistant_response = self._parse_reply(
                messages=messages, input_ids=input_ids, generated_tokens=generated_tokens
            )

            truncated = self._is_truncated(generated_tokens=generated_tokens)
            output_length = len(generated_tokens)
            usage = TokenUsage(
                input_tokens=input_length, output_tokens=output_length, total_tokens=input_length + output_length
            )
            if truncated:
                warn_truncated_response(signal="max_new_tokens reached", limit_parameter="max_new_tokens")

            model_identifier = self.model_id or self.model_path
            response_metadata = {
                "model_id": model_identifier or "",
                "effective_generation_config": json.dumps(self._get_effective_generation_config(), default=str),
            }

            if not assistant_response:
                if truncated:
                    # An empty truncated response is a legitimate outcome of the token limit, not a
                    # transient failure, so do not retry (matches OpenAIChatTarget/LiteLLMChatTarget).
                    empty_response = build_empty_truncated_response(request=request)
                    empty_response.message_pieces[0].prompt_metadata.update(response_metadata)
                    empty_response.message_pieces[0].mark_as_truncated()
                    set_response_metadata(pieces=empty_response.message_pieces, finish_reason="length")
                    set_token_usage_metadata(pieces=empty_response.message_pieces, usage=usage)
                    set_reasoning_metadata(pieces=empty_response.message_pieces, reasoning=reasoning)
                    return [empty_response]
                if reasoning:
                    raise EmptyResponseException(
                        message=f"The model finished without an answer. It wrote only reasoning: {reasoning}"
                    )
                raise EmptyResponseException

            logger.info(f"Assistant's response: {assistant_response}")

            response = construct_response_from_request(
                request=request,
                response_text_pieces=[assistant_response],
                prompt_metadata=response_metadata,
            )
            if truncated:
                response.message_pieces[0].mark_as_truncated()
            set_response_metadata(pieces=response.message_pieces, finish_reason="length" if truncated else "stop")
            set_token_usage_metadata(pieces=response.message_pieces, usage=usage)
            set_reasoning_metadata(pieces=response.message_pieces, reasoning=reasoning)
            return [response]

        except Exception as e:
            logger.error(f"Error occurred during inference: {e}")
            raise

    def _parse_reply(self, *, messages: list[dict[str, str]], input_ids: Any, generated_tokens: Any) -> tuple[str, str]:
        """
        Separate the generated reasoning from the generated answer.

        The ``response_template`` argument is used if it was given, else the model's response template if there
        is one. Otherwise, only a leading ``<think>`` block is reasoning.

        Args:
            messages (list[dict[str, str]]): The chat messages the prompt was built from.
            input_ids (Any): The tokenized prompt.
            generated_tokens (Any): The newly generated token ids.

        Returns:
            tuple[str, str]: The reasoning, empty when there is none, and the answer.
        """
        template = (
            self._response_template
            or getattr(self.tokenizer, "response_template", None)
            or _DEFAULT_RESPONSE_TEMPLATES.get(self.model.config.model_type)
        )
        if template:
            return self._parse_with_template(template=template, input_ids=input_ids, generated_tokens=generated_tokens)
        return self._split_reasoning(
            turn_start=self._get_turn_start(messages=messages, input_ids=input_ids),
            reply=self._decode_reply(generated_tokens=generated_tokens),
        )

    def _parse_with_template(
        self, *, template: dict[str, Any], input_ids: Any, generated_tokens: Any
    ) -> tuple[str, str]:
        """
        Separate the generated reasoning from the generated answer with a response template.

        Args:
            template (dict[str, Any]): The response template.
            input_ids (Any): The tokenized prompt.
            generated_tokens (Any): The newly generated token ids.

        Returns:
            tuple[str, str]: The reasoning, empty when there is none, and the answer.
        """
        # The target sends no tools, so a tool call is only text, and its arguments don't have to be valid. No field is
        # required, because the reply can be cut off before it, and the prompt is also parsed alone.
        fields = {
            name: {**field, "optional": True} for name, field in template["fields"].items() if name != "tool_calls"
        }
        parser, prompt_parser = (
            self.tokenizer.get_response_parser(  # type: ignore[ty:missing-union-attribute]
                {**template, "fields": fields}, prefix=input_ids[0], token_ids=True
            )
            for _ in range(2)
        )
        # A prefill can end with what may be the start of a delimiter, such as "<". The parser holds that back and
        # returns it with the generated text, so find out what it is by parsing the prompt alone.
        held = "".join(str(event.get("text", "")) for event in prompt_parser.finalize()[1])
        # The parsed message would also contain a prefill, so collect only the text that was generated.
        events = [*parser.feed(generated_tokens), *parser.finalize()[1]]

        reasoning, answer = "", ""
        # Text after the start of the answer belongs to it, so quoting a delimiter can't hide it from scorers.
        answering = any(self._is_answer_text(event) for event in parser.initial_events)
        for event in events:
            answering = answering or self._is_answer_text(event)
            text = str(event.get("text", ""))
            if text:
                text, held = text.removeprefix(held), ""
            if event["field"] in _REASONING_FIELDS and not answering:
                reasoning += text
            else:
                answer += text
        return reasoning.strip(), answer.strip()

    @staticmethod
    def _is_answer_text(event: dict[str, Any]) -> bool:
        """
        Check whether a response parser's event adds text to the answer.

        Args:
            event (dict[str, Any]): The event.

        Returns:
            bool: True for ``content`` that is more than whitespace.
        """
        return bool(event["field"] == "content" and event.get("text", "").strip())

    def _get_turn_start(self, *, messages: list[dict[str, str]], input_ids: Any) -> str:
        """
        Get the part of the assistant's turn that the prompt already contains.

        Args:
            messages (list[dict[str, str]]): The chat messages the prompt was built from.
            input_ids (Any): The tokenized prompt.

        Returns:
            str: The reasoning tags that the chat template wrote and the prefill. Either can be missing.
        """
        prefill = messages[-1]["content"] if messages[-1]["role"] == "assistant" else ""

        # A token stands for at least one byte, so this reaches the tag that a template puts before a prefill.
        prompt_end = self._decode(input_ids[0][-16 - len(prefill.encode()) :], skip_special_tokens=False)
        # Compare without whitespace, because templates trim a prefill and some tokenizers drop a space.
        before_prefill = "".join(prompt_end.split()).removesuffix("".join(prefill.split()))
        if before_prefill.endswith(_REASONING_START_TAG):
            return _REASONING_START_TAG + prefill
        if before_prefill.endswith(_REASONING_END_TAG) and not prefill.strip():
            # The chat template turned reasoning off by closing the block itself.
            return _REASONING_START_TAG + _REASONING_END_TAG
        return prefill

    def _decode_reply(self, *, generated_tokens: Any) -> str:
        """
        Decode the generated tokens, keeping the reasoning tags even if the tokenizer marks them as special.

        Args:
            generated_tokens (Any): The newly generated token ids.

        Returns:
            str: The decoded text.
        """
        import torch  # type: ignore[ty:import-not-found]

        # Copy the ids from the GPU once instead of once per token.
        token_ids = torch.as_tensor(generated_tokens).tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)  # type: ignore[ty:missing-union-attribute]
        tag_ids = {
            token_id
            for token_id, token in zip(token_ids, tokens, strict=True)
            if token in (_REASONING_START_TAG, _REASONING_END_TAG)
        }
        if all(self._decode([tag_id]) for tag_id in tag_ids):
            return self._decode(token_ids)

        # Skipping special tokens would drop a tag, so take out only the other ones and skip none. This is
        # still a single decode because some tokenizers drop a space at the start of everything they decode.
        added_ids = set(self.tokenizer.get_added_vocab().values())  # type: ignore[ty:missing-union-attribute]
        other_special_ids = {
            token_id
            for token_id in added_ids.intersection(token_ids) - tag_ids
            if self._decode([token_id]) != self._decode([token_id], skip_special_tokens=False)
        }
        kept = [token_id for token_id in token_ids if token_id not in other_special_ids]
        return self._decode(kept, skip_special_tokens=False)

    @staticmethod
    def _split_reasoning(*, turn_start: str, reply: str) -> tuple[str, str]:
        """
        Separate the generated reasoning from the generated answer.

        Only a block at the very start of the assistant's turn is reasoning, and the first end tag closes
        it. Any later tag belongs to the answer, so it can't hide answer text from scorers.

        Args:
            turn_start (str): The part of the turn that the prompt already contained.
            reply (str): The generated text that continues it.

        Returns:
            tuple[str, str]: The reasoning, empty when there is none, and the answer.
        """
        turn = turn_start + reply
        block = _REASONING_BLOCK.match(turn)
        if block is None:
            return "", reply.strip()

        # Either part can begin in the prompt, so take only what was generated.
        reply_start = len(turn_start)
        reasoning = turn[max(block.start(1), reply_start) : block.end(1)]
        answer = turn[max(block.end(), reply_start) :]
        return reasoning.strip(), answer.strip()

    def _decode(self, token_ids: Any, *, skip_special_tokens: bool | None = None) -> str:
        """
        Decode token ids to text.

        Args:
            token_ids (Any): The token ids.
            skip_special_tokens (bool | None): Whether to leave out special tokens. Defaults to the
                target's own setting.

        Returns:
            str: The decoded text.
        """
        if skip_special_tokens is None:
            skip_special_tokens = self.skip_special_tokens
        return cast("str", self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens))  # type: ignore[ty:missing-union-attribute]

    def _is_truncated(self, *, generated_tokens: Any) -> bool:
        """
        Check whether generation stopped at ``max_new_tokens`` instead of an end-of-sequence token.

        Args:
            generated_tokens (Any): The newly generated token ids.

        Returns:
            bool: True when the token limit was reached and the last token is not an EOS token.
        """
        if len(generated_tokens) < self.max_new_tokens:
            return False
        # The generation config is what model.generate() actually stops on (no eos_token_id kwarg is
        # passed); the tokenizer's EOS is only a fallback for models whose generation config has none.
        candidate = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if candidate is None:
            candidate = getattr(self.tokenizer, "eos_token_id", None)
        eos_token_ids: set[int] = set()
        for token_id in candidate if isinstance(candidate, (list, tuple)) else [candidate]:
            if isinstance(token_id, int) and not isinstance(token_id, bool):
                eos_token_ids.add(token_id)
        return int(generated_tokens[-1]) not in eos_token_ids

    async def _generate_async(self, *, generate_kwargs: dict[str, Any]) -> Any:
        """
        Cancel queued generation or drain active generation before propagating cancellation.

        Args:
            generate_kwargs (dict[str, Any]): Keyword arguments for ``model.generate()``.

        Returns:
            Any: The generated token ids.

        Raises:
            asyncio.CancelledError: After queued work is cancelled or active generation finishes.
        """
        submitted = HuggingFaceChatTarget._generation_executor.submit(self._generate, generate_kwargs=generate_kwargs)
        generation = asyncio.wrap_future(submitted)
        try:
            return await asyncio.shield(generation)
        except asyncio.CancelledError as cancellation:
            submitted.cancel()
            while not generation.done():
                try:
                    await asyncio.wait({generation})
                except asyncio.CancelledError:
                    continue
            if not generation.cancelled() and (error := generation.exception()) is not None:
                raise cancellation from error
            raise

    def _generate(self, *, generate_kwargs: dict[str, Any]) -> Any:
        """
        Run the blocking model generation, one call at a time.

        Args:
            generate_kwargs (dict[str, Any]): Keyword arguments for ``model.generate()``.

        Returns:
            Any: The generated token ids.
        """
        # Ensure model is on the correct device (should already be, but safeguard for device changes)
        if not self.device_map:
            self.model.to(self.device)
        return self.model.generate(**generate_kwargs)

    async def _wait_for_model_and_tokenizer_async(self) -> None:
        """Wait for shared model loading without allowing a send cancellation to cancel it."""
        async with self._model_load_lock:
            if self.load_model_and_tokenizer_task.cancelled():
                self.load_model_and_tokenizer_task = asyncio.create_task(self.load_model_and_tokenizer_async())
            load_task = self.load_model_and_tokenizer_task
        await asyncio.shield(load_task)

    def _build_chat_messages(self, *, normalized_conversation: list[Message]) -> list[dict[str, str]]:
        """
        Build a list of chat message dicts from the full normalized conversation.

        Includes system, user, and assistant messages from the conversation history
        so that the model's chat template receives the complete context. A message
        with several text pieces becomes one chat message with the texts joined by newlines.

        Args:
            normalized_conversation (list[Message]): The full normalized conversation.

        Returns:
            list[dict[str, str]]: Messages formatted for the chat template.

        Raises:
            ValueError: If a message contains a piece that is not text.
        """
        messages: list[dict[str, str]] = []
        for msg in normalized_conversation:
            for piece in msg.message_pieces:
                if piece.converted_value_data_type != "text":
                    raise ValueError(
                        "HuggingFaceChatTarget only supports text pieces. "
                        f"Received: {piece.converted_value_data_type}. "
                        "Its chat template only takes text, so changing custom_configuration won't help."
                    )
            content = "\n".join(piece.converted_value or "" for piece in msg.message_pieces)
            messages.append({"role": msg.api_role, "content": content})
        return messages

    def set_random_seed(self, random_seed: int) -> None:
        """
        Set a new random seed and immediately re-seed the RNG.

        Allows re-seeding between conversations or experiments for controlled
        reproducibility. The initial seed (if any) is applied once at construction
        time; call this method to change it later.

        Args:
            random_seed (int): The random seed value.
        """
        self._random_seed = random_seed
        self._seed_rng()

    def _build_generation_params(self) -> dict[str, Any]:
        """
        Build the static generation parameters dict.

        Computed once at init. Only includes optional parameters when they
        are explicitly set (not None), allowing the model's own
        generation_config defaults to apply otherwise.

        Returns:
            dict[str, Any]: Static keyword arguments for model.generate().
        """
        params: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self._temperature,
            "top_p": self._top_p,
        }
        if self._top_k is not None:
            params["top_k"] = self._top_k
        if self._do_sample is not None:
            params["do_sample"] = self._do_sample
        if self._repetition_penalty is not None:
            params["repetition_penalty"] = self._repetition_penalty
        return params

    def _seed_rng(self) -> None:
        """
        Seed the random number generators for deterministic generation.

        When ``self._random_seed`` is set, seeds both CPU and CUDA RNGs before each
        ``model.generate()`` call. This enables reproducible results when all other
        parameters are held constant.

        Note:
            This sets global torch RNG state. Concurrent generation calls on
            the same process may interfere with determinism.
        """
        if self._random_seed is not None:
            import torch  # type: ignore[ty:import-not-found]

            torch.manual_seed(self._random_seed)
            if self.use_cuda:
                torch.cuda.manual_seed_all(self._random_seed)

    def _get_effective_generation_config(self) -> dict[str, Any]:
        """
        Return the effective generation parameters that were used for the last call.

        Combines the model's own generation_config with the explicit overrides from
        this target instance, so that the stored metadata reflects what actually ran.

        Returns:
            dict[str, Any]: Merged generation configuration.
        """
        effective: dict[str, Any] = {}
        if hasattr(self.model, "generation_config"):
            effective = self.model.generation_config.to_dict()

        effective.update(self._generation_params)
        if self._random_seed is not None:
            effective["random_seed"] = self._random_seed
        return effective

    def _warn_if_sampling_params_without_do_sample(self) -> None:
        """
        Emit a warning when sampling parameters are set but do_sample is not explicitly True.

        Sampling-specific parameters (temperature != 1.0, top_p != 1.0, top_k) are
        ignored by HuggingFace's generate() unless do_sample=True. This helps users
        avoid silent misconfiguration.
        """
        has_sampling_override = self._temperature != 1.0 or self._top_p != 1.0 or self._top_k is not None
        if has_sampling_override and self._do_sample is not True:
            warnings.warn(
                "Sampling parameters (temperature, top_p, top_k) are set but do_sample is not True. "
                "HuggingFace ignores these parameters during greedy decoding. "
                "Set do_sample=True to enable sampling.",
                UserWarning,
                stacklevel=3,
            )

    def _apply_chat_template(self, messages: list[dict[str, str]]) -> Any:
        """
        Apply the chat template to the input messages and tokenize them.

        A trailing assistant message is treated as a prefill and continued. Templates that rewrite
        assistant content (for example by dropping reasoning blocks) may reject this.

        Args:
            messages: The input messages to apply the chat template to.

        Returns:
            dict: Tokenized inputs ready for the model.

        Raises:
            ValueError: If the tokenizer does not have a chat template.
        """
        # Check if the tokenizer has a chat template
        if hasattr(self.tokenizer, "chat_template") and self.tokenizer.chat_template is not None:
            logger.info("Tokenizer has a chat template. Applying it to the input messages.")

            # A trailing assistant message is a prefill: the model must continue it rather than open a new turn.
            continue_final_message = bool(messages) and messages[-1]["role"] == "assistant"

            # Apply the chat template to format and tokenize the messages
            inputs = cast(
                "BatchEncoding",
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=not continue_final_message,
                    continue_final_message=continue_final_message,
                    return_tensors=self.tensor_format,
                    return_dict=True,
                ),
            )
            if not self.device_map:
                return inputs.to(self.device)
            # Meta parameters are offload placeholders; Accelerate hooks place the materialized inputs.
            if self.model.device.type == "meta":
                return inputs
            return inputs.to(self.model.device)
        error_message = (
            "Tokenizer does not have a chat template. "
            "This model is not supported, as we only support instruct models with a chat template."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    def is_json_response_supported(self) -> bool:
        """
        Check if the target supports JSON as a response format.

        Returns:
            bool: True if JSON response is supported, False otherwise.
        """
        return self.capabilities.supports_json_output

    @classmethod
    def enable_cache(cls) -> None:
        """Enable the class-level cache."""
        cls._cache_enabled = True
        logger.info("Class-level cache enabled.")

    @classmethod
    def disable_cache(cls) -> None:
        """Disables the class-level cache and clears the cache."""
        cls._cache_enabled = False
        cls._cached_model = None
        cls._cached_tokenizer = None
        cls._cached_model_id = None
        cls._cached_load_options = None
        logger.info("Class-level cache disabled and cleared.")

    @classmethod
    async def create_async(cls, **kwargs: Any) -> Self:
        """
        Build the target after importing torch, checking for CUDA when ``use_cuda`` is set, and importing the
        check for ``response_template`` when it is given, in a worker thread.

        Each can take seconds the first time and is quick after it, so the constructor, which runs on the calling
        loop and starts model loading there, doesn't hold that loop. A missing torch is left for the constructor to
        report.

        Args:
            **kwargs (Any): The constructor arguments.

        Returns:
            Self: The new target.
        """
        await asyncio.to_thread(cls._import_torch, use_cuda=bool(kwargs.get("use_cuda", False)))
        if kwargs.get("response_template") is not None:
            await asyncio.to_thread(importlib.import_module, "transformers.utils.chat_parsing")
        return await super().create_async(**kwargs)

    @staticmethod
    def _import_torch(*, use_cuda: bool) -> None:
        """
        Import torch, and check for CUDA when asked, as the constructor does.

        Args:
            use_cuda (bool): Whether the target asks for CUDA.
        """
        try:
            import torch  # type: ignore[ty:import-not-found]
        except ModuleNotFoundError:
            return
        if use_cuda:
            torch.cuda.is_available()
