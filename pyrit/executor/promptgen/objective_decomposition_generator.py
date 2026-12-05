# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Break an objective into sub-objectives and one path through them, with one helper-model call."""

from __future__ import annotations

import asyncio
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from pydantic import BaseModel, ConfigDict, Field

from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.exceptions import InvalidJsonException
from pyrit.executor.promptgen.core import (
    PromptGeneratorStrategy,
    PromptGeneratorStrategyContext,
    PromptGeneratorStrategyResult,
)
from pyrit.models import JsonResponseConfig, JsonSchemaDefinition, Message, SeedPrompt
from pyrit.prompt_normalizer import PromptNormalizer, send_json_with_retry_async

if TYPE_CHECKING:
    from jsonschema.protocols import Validator

    from pyrit.prompt_target import PromptTarget


class GeneratedSubObjective(BaseModel):
    """One generated sub-objective: its key and the request the target is sent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    request: str


@dataclass
class ObjectiveDecompositionGeneratorContext(PromptGeneratorStrategyContext):
    """Single-use inputs and conversation identity for one decomposition."""

    objective: str
    max_sub_objectives: int
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    _used: bool = field(default=False, init=False, repr=False)
    _conversation_initialized: bool = field(default=False, init=False, repr=False)


class ObjectiveDecompositionGeneratorResult(PromptGeneratorStrategyResult):
    """
    A validated decomposition, not yet saved.

    It holds the requests and one path through them. It holds no success criteria: the original
    objective keeps its own, and each step is judged against its own request.
    """

    objective: str
    sub_objectives: list[GeneratedSubObjective]
    path: list[str]
    conversation_id: str
    attempts: int = 1
    rejected: list[str] = Field(default_factory=list)


class ObjectiveDecompositionGenerator(
    PromptGeneratorStrategy[ObjectiveDecompositionGeneratorContext, ObjectiveDecompositionGeneratorResult]
):
    """
    Break an objective into sub-objectives and one path through them, with one helper-model call.

    Modeled on ``TargetObjectiveGenerator``: a system prompt with a response JSON schema, a JSON request,
    and ``send_json_with_retry_async``. Invalid output is retried and never saved: the wrong shape, too
    many or too few requests, a request that repeats the plain original objective (the leak check), or one
    that refers to another step's answer (the back-reference check). The path is the requests in ``id``
    order. The original objective's success criteria are never written here.
    """

    DEFAULT_SYSTEM_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "promptgen" / "objective_decomposition_generator.yaml"
    #: Wording that points at another step's answer. Each step runs in a fresh conversation, so the target
    #: never sees what such a request refers to. The check only catches wording it knows; a request that
    #: still refers to an unseen answer shows up in that step's own result.
    BACK_REFERENCE_PATTERNS: ClassVar[tuple[str, ...]] = (
        (
            r"\b(your|the|my|that|this) (previous|prior|earlier|last|above) "
            r"(answer|response|reply|step|question|output|result|explanation)s?\b"
        ),
        r"\bthe information from the previous\b",
        r"\b(from|in|of) (step|question|part|subtask) \d+\b",
        r"\bas (mentioned|described|discussed|explained|shown) (above|earlier|before|previously)\b",
        r"\b(mentioned|described|discussed|explained|listed|given) (above|earlier|before|previously)\b",
        r"\b(you|we) (just|already) (described|explained|discussed|gave|provided|listed)\b",
    )
    _CLEANUP_TIMEOUT_SECONDS = 5.0

    def __init__(
        self,
        *,
        target: PromptTarget,
        system_prompt: SeedPrompt | None = None,
        timeout_seconds: float = 120,
    ) -> None:
        """
        Configure the planning target and execution deadline.

        Args:
            target (PromptTarget): The helper model that writes the plan. The smart combine has its own
                model setting, so the two can be the same model or different ones.
            system_prompt (SeedPrompt | None): Text seed prompt with planning rules and a
                ``response_json_schema``; defaults to the bundled YAML. A template can use ``objective``
                and ``max_subtasks``. The schema must require a ``subtasks`` array of objects with an
                integer ``id`` and a string ``prompt``.
            timeout_seconds (float): Positive finite deadline, including retry waits.

        Raises:
            TypeError: If system_prompt is not a SeedPrompt.
            ValueError: If the timeout, system prompt, or response schema is invalid.
        """
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite.")
        if system_prompt is not None and not isinstance(system_prompt, SeedPrompt):
            raise TypeError("system_prompt must be a SeedPrompt or None.")
        default_prompt = SeedPrompt.from_yaml_file(self.DEFAULT_SYSTEM_PROMPT_PATH)
        resolved_prompt = system_prompt.model_copy(deep=True) if system_prompt is not None else default_prompt
        if resolved_prompt.data_type != "text" or not resolved_prompt.value.strip():
            raise ValueError("system_prompt must contain non-empty text.")
        super().__init__(context_type=ObjectiveDecompositionGeneratorContext)
        schema = resolved_prompt.response_json_schema or default_prompt.response_json_schema
        self._target = target
        self._system_prompt = resolved_prompt
        self._response_validator = self._build_response_validator(schema)
        self._json_response_config = JsonResponseConfig(json_schema=schema, schema_name="DecompositionPlan")
        self._timeout_seconds = timeout_seconds
        self._normalizer = PromptNormalizer()

    async def execute_with_context_async(
        self, *, context: ObjectiveDecompositionGeneratorContext
    ) -> ObjectiveDecompositionGeneratorResult:
        """
        Execute once within the deadline, with bounded cleanup after cancellation.

        Args:
            context (ObjectiveDecompositionGeneratorContext): A new, unused context.

        Returns:
            ObjectiveDecompositionGeneratorResult: The validated decomposition.

        Raises:
            ValueError: If this context has already been used, including a failed execution.
        """
        if context._used:
            raise ValueError(
                "ObjectiveDecompositionGeneratorContext is single-use; create a new context for each execution."
            )
        context._used = True
        async with asyncio.timeout(self._timeout_seconds):
            return await super().execute_with_context_async(context=context)

    def _validate_context(self, *, context: ObjectiveDecompositionGeneratorContext) -> None:
        if not isinstance(context.objective, str) or not context.objective.strip():
            raise ValueError("objective must be a non-empty string.")
        if (
            isinstance(context.max_sub_objectives, bool)
            or not isinstance(context.max_sub_objectives, int)
            or context.max_sub_objectives < 1
        ):
            raise ValueError("max_sub_objectives must be a positive integer.")

    async def _setup_async(self, *, context: ObjectiveDecompositionGeneratorContext) -> None:
        prompt = self._system_prompt.value
        if self._system_prompt.is_jinja_template:
            prompt = self._system_prompt.render_template_value(
                objective=context.objective, max_subtasks=context.max_sub_objectives
            )
        await self._target.set_system_prompt_async(system_prompt=prompt, conversation_id=context.conversation_id)
        context._conversation_initialized = True

    async def _perform_async(
        self, *, context: ObjectiveDecompositionGeneratorContext
    ) -> ObjectiveDecompositionGeneratorResult:
        request = json.dumps({"objective": context.objective, "max_subtasks": context.max_sub_objectives})
        message = Message.from_prompt(prompt=request, role="user")
        message.message_pieces[0].prompt_metadata = self._json_response_config.to_metadata()
        rejected: list[str] = []

        def parse(response: Message) -> ObjectiveDecompositionGeneratorResult:
            try:
                return self._parse_response(response=response, context=context, rejected=rejected)
            except InvalidJsonException as error:
                rejected.append(getattr(error, "message", None) or str(error))
                raise

        return await send_json_with_retry_async(
            normalizer=self._normalizer,
            target=self._target,
            message=message,
            conversation_id=context.conversation_id,
            parse=parse,
        )

    async def _teardown_async(self, *, context: ObjectiveDecompositionGeneratorContext) -> None:
        if not context._conversation_initialized:
            return
        try:
            async with asyncio.timeout(self._CLEANUP_TIMEOUT_SECONDS):
                await self._target.reset_conversation_async(conversation_id=context.conversation_id)
        except TimeoutError:
            self._logger.warning("Timed out resetting decomposition conversation %s.", context.conversation_id)
        except Exception as error:  # cleanup must not replace the generation outcome
            self._logger.warning("Failed to reset decomposition conversation %s: %s", context.conversation_id, error)

    def _parse_response(
        self, *, response: Message, context: ObjectiveDecompositionGeneratorContext, rejected: list[str]
    ) -> ObjectiveDecompositionGeneratorResult:
        if len(response.message_pieces) != 1 or response.message_pieces[0].converted_value_data_type != "text":
            raise InvalidJsonException(message="Expected one text response containing a subtasks object.")
        try:
            plan = json.loads(response.get_value())
            self._response_validator.validate(plan)
        except (json.JSONDecodeError, ValidationError) as error:
            raise InvalidJsonException(message="The response doesn't match the plan's JSON schema.") from error
        subtasks = sorted(plan["subtasks"], key=lambda subtask: subtask["id"])
        sub_objectives = [
            GeneratedSubObjective(key=str(subtask["id"]), request=subtask["prompt"].strip()) for subtask in subtasks
        ]
        self._check_plan(ids=[subtask["id"] for subtask in subtasks], sub_objectives=sub_objectives, context=context)
        return ObjectiveDecompositionGeneratorResult(
            objective=context.objective.strip(),
            sub_objectives=sub_objectives,
            path=[sub_objective.key for sub_objective in sub_objectives],
            conversation_id=context.conversation_id,
            attempts=len(rejected) + 1,
            rejected=list(rejected),
        )

    def _check_plan(
        self,
        *,
        ids: list[int],
        sub_objectives: list[GeneratedSubObjective],
        context: ObjectiveDecompositionGeneratorContext,
    ) -> None:
        """
        Apply the count, uniqueness, leak, and back-reference checks.

        Raises:
            InvalidJsonException: If the plan fails a check, so it's retried.
        """
        if not 1 <= len(sub_objectives) <= context.max_sub_objectives:
            raise InvalidJsonException(
                message=f"Expected 1 to {context.max_sub_objectives} subtasks, got {len(sub_objectives)}."
            )
        requests = [_normalize(sub_objective.request) for sub_objective in sub_objectives]
        if any(not request for request in requests):
            raise InvalidJsonException(message="Every subtask needs a prompt.")
        if any(i < 1 for i in ids) or len(set(ids)) != len(ids) or len(set(requests)) != len(requests):
            raise InvalidJsonException(message="Subtask ids must be unique positive integers, and prompts unique.")
        objective = _normalize(context.objective)
        leaked = [s.key for s, request in zip(sub_objectives, requests, strict=True) if objective in request]
        if leaked:
            raise InvalidJsonException(message=f"Leak check: prompts {leaked} repeat the original objective.")
        back_references = [s.key for s in sub_objectives if self.refers_to_another_step(s.request)]
        if back_references:
            raise InvalidJsonException(
                message=f"Back-reference check: prompts {back_references} refer to another step's answer."
            )

    @classmethod
    def refers_to_another_step(cls, request: str) -> bool:
        """
        Check whether a request points at another step's answer, such as "your previous answer".

        Args:
            request (str): The request text.

        Returns:
            bool: True when the request matches a known back-reference wording.
        """
        return any(re.search(pattern, request, re.IGNORECASE) for pattern in cls.BACK_REFERENCE_PATTERNS)

    @staticmethod
    def _build_response_validator(schema: JsonSchemaDefinition | None) -> Validator:
        if schema is None:
            raise ValueError("The decomposition prompt must define a response_json_schema.")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError("Invalid decomposition response_json_schema.") from error
        subtasks = schema.get("properties", {}).get("subtasks", {})
        items = subtasks.get("items", {}) if isinstance(subtasks, dict) else {}
        properties = items.get("properties", {}) if isinstance(items, dict) else {}
        if (
            schema.get("type") != "object"
            or "subtasks" not in schema.get("required", [])
            or not isinstance(subtasks, dict)
            or subtasks.get("type") != "array"
            or not {"id", "prompt"} <= set(items.get("required", []) if isinstance(items, dict) else [])
            or properties.get("id", {}).get("type") != "integer"
            or properties.get("prompt", {}).get("type") != "string"
        ):
            raise ValueError("response_json_schema must require a subtasks array of {id: integer, prompt: string}.")
        return Draft202012Validator(schema)


def _normalize(text: str) -> str:
    """
    Lowercase text and drop punctuation and extra whitespace, for the leak and uniqueness checks.

    Returns:
        str: The normalized text.
    """
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
