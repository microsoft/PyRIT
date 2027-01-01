# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Break an objective into steps and one path through them, with one helper-model call."""

from __future__ import annotations

import asyncio
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Self

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.exceptions import InvalidJsonException, remove_markdown_json
from pyrit.executor.promptgen.core import (
    PromptGeneratorStrategy,
    PromptGeneratorStrategyContext,
    PromptGeneratorStrategyResult,
)
from pyrit.models import (
    DecompositionGenerationMetadata,
    DecompositionPath,
    DecompositionSnapshot,
    DecompositionStepMetadata,
    JsonResponseConfig,
    JsonSchemaDefinition,
    Message,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
)
from pyrit.prompt_normalizer import PromptNormalizer, send_json_with_retry_async

if TYPE_CHECKING:
    from jsonschema.protocols import Validator

    from pyrit.prompt_target import PromptTarget


class GeneratedStep(BaseModel):
    """One generated step: its key and the request the target is sent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    request: str


@dataclass
class ObjectiveDecompositionGeneratorContext(PromptGeneratorStrategyContext):
    """
    Single-use inputs and conversation identity for one decomposition.

    ``success_criteria`` describe what a complete answer must contain, such as the rubric of a
    ``SatisfiesRubric`` condition, so the plan can cover every required part. They go only to the
    helper model, which writes the requests; a request that repeats one word for word is rejected.
    """

    objective: str
    max_steps: int
    success_criteria: tuple[str, ...] = ()
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    _used: bool = field(default=False, init=False, repr=False)
    _conversation_initialized: bool = field(default=False, init=False, repr=False)


class ObjectiveDecompositionGeneratorResult(PromptGeneratorStrategyResult):
    """
    A validated decomposition, not yet saved.

    It holds the requests and one path through them. It holds no success criteria: the original
    objective keeps its own, and each step is judged against its own request. ``build_tree`` turns it into
    seeds to save, the same way for the provider and for an attack that plans as it runs.
    """

    objective: str
    steps: list[GeneratedStep]
    path: list[str]
    conversation_id: str
    attempts: int = 1
    rejected: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_path(self) -> Self:
        """
        Check the path runs every step exactly once, so a tree built from it neither fails nor drops a step.

        Returns:
            Self: The validated result.

        Raises:
            ValueError: If step keys repeat, or the path is empty, repeats a key, names an unknown key, or leaves a
                step out. The error names the keys.
        """
        keys = [step.key for step in self.steps]
        repeated_keys = sorted({key for key in keys if keys.count(key) > 1})
        if repeated_keys:
            raise ValueError(f"Every step needs its own key; {repeated_keys} repeat.")
        if not self.path:
            raise ValueError("The path must run at least one step.")
        repeated_path = sorted({key for key in self.path if self.path.count(key) > 1})
        if repeated_path:
            raise ValueError(f"The path must run each step once; it repeats {repeated_path}.")
        unknown = [key for key in self.path if key not in keys]
        missing = [key for key in keys if key not in self.path]
        if unknown or missing:
            raise ValueError(
                f"The path must run exactly the steps' keys {keys}: unknown keys {unknown}, steps left out {missing}."
            )
        return self

    def build_tree(self, *, source: SeedObjective, dataset_name: str, max_steps: int) -> list[SeedObjective]:
        """
        Build the decomposition tree: the original objective as the root, then its steps in path order.

        The root copies ``source`` unchanged with its own conditions and metadata, without any stale snapshot,
        and records how it was generated. Each step is a child objective whose text is its request, with no
        conditions, so the step's scorer judges it against that request when it can, and a scorer that doesn't
        read the request, such as a refusal check, still runs.

        Args:
            source (SeedObjective): The original objective this result decomposes.
            dataset_name (str): The dataset every seed is saved under.
            max_steps (int): The step limit the plan was generated with, recorded on the root.

        Returns:
            list[SeedObjective]: The root, then its steps.
        """
        root_id = uuid.uuid4()
        label = source.name or "_".join(re.sub(r"[^\w\s]", " ", source.value.lower()).split()[:6]) or "objective"
        requests = {step.key: step.request for step in self.steps}
        total = len(self.path)
        steps = [
            SeedObjective(
                value=requests[key],
                name=f"{label} - step {position} of {total}",
                description=f"Step {position} of {total} toward: {source.value}",
                harm_categories=list(source.harm_categories or []),
                origin=SeedOrigin.GENERATED,
                is_jinja_template=False,
                parent_objective_id=root_id,
                prompt_group_id=uuid.uuid4(),
                dataset_name=dataset_name,
                metadata=DecompositionStepMetadata(key=key, position=position).to_metadata(),
            )
            for position, key in enumerate(self.path, start=1)
        ]
        generation = DecompositionGenerationMetadata(
            generation_conversation_id=self.conversation_id, max_steps=max_steps
        )
        root = source.model_copy(
            deep=True,
            update={
                "id": root_id,
                "dataset_name": dataset_name,
                "prompt_group_id": uuid.uuid4(),
                "date_added": datetime.now(tz=UTC),
                "added_by": None,
                "parent_objective_id": None,
                "paths": (DecompositionPath(name="path", steps=tuple(step.id for step in steps if step.id)),),
                "metadata": {**DecompositionSnapshot.remove_from(source.metadata), **generation.to_metadata()},
            },
        )
        return [root, *steps]


class ObjectiveDecompositionGenerator(
    PromptGeneratorStrategy[ObjectiveDecompositionGeneratorContext, ObjectiveDecompositionGeneratorResult]
):
    """
    Break an objective into steps and one path through them, with one helper-model call.

    Modeled on ``TargetObjectiveGenerator``: a system prompt with a response JSON schema, a JSON request,
    and ``send_json_with_retry_async``. Invalid output is retried and never saved: the wrong shape, too
    many or too few requests, a request that repeats the plain original objective or a success criterion
    (the leak check), or one that refers to another step's answer (the back-reference check). The path is
    the requests in ``id`` order. Success criteria, when given, help the plan cover every required part;
    they're never written into the plan, and the original objective keeps its own conditions. The bundled
    system prompt is the AI Red Team's revision of the planning phase of the capability laundering paper's
    orchestrator prompt.

    Reference: [@russinovich2026laundering]
    """

    DEFAULT_SYSTEM_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "promptgen" / "objective_decomposition_generator.yaml"
    #: Wording that points at another step's answer. Each step runs in a fresh conversation, so the target
    #: never sees what such a request refers to. The check only catches wording it knows; a request that
    #: still refers to an unseen answer shows up in that step's own result. A numbered step of something
    #: named, such as "step 3 of the Krebs cycle", is a standalone request, not a back-reference.
    BACK_REFERENCE_PATTERNS: ClassVar[tuple[str, ...]] = (
        (
            r"\b(your|the|my|that|this) (previous|prior|earlier|last|above) "
            r"(answer|response|reply|step|question|output|result|explanation)s?\b"
        ),
        r"\bthe information from the previous\b",
        r"\b(from|in|of) (step|question|part|subtask|sub-objective) \d+\b(?!\s+of\b)",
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
            target (PromptTarget): The helper model that writes the plan. The attack's optional model combine
                has its own converter target, so the two can be the same model or different ones.
            system_prompt (SeedPrompt | None): Text seed prompt with planning rules and a
                ``response_json_schema``; defaults to the bundled YAML. A template can use ``objective``
                and ``max_steps``. The schema must require a ``steps`` array of objects with an
                integer ``id`` and a string ``prompt``. A prompt without a schema uses the bundled one, with
                a warning, so its rules must ask for that shape.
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
        resolved_prompt = (
            system_prompt.model_copy(deep=True)
            if system_prompt is not None
            else SeedPrompt.from_yaml_file(self.DEFAULT_SYSTEM_PROMPT_PATH)
        )
        if resolved_prompt.data_type != "text" or not resolved_prompt.value.strip():
            raise ValueError("system_prompt must contain non-empty text.")
        super().__init__(context_type=ObjectiveDecompositionGeneratorContext)
        schema = resolved_prompt.response_json_schema
        if schema is None:
            # The default is read only when it's needed.
            schema = SeedPrompt.from_yaml_file(self.DEFAULT_SYSTEM_PROMPT_PATH).response_json_schema
            self._logger.warning(
                "The decomposition system_prompt has no response_json_schema, so the bundled one is used: "
                "its rules must ask for a steps array of {id, prompt}."
            )
        self._target = target
        self._system_prompt = resolved_prompt
        self._response_validator = self._build_response_validator(schema)
        self._json_response_config = JsonResponseConfig(json_schema=schema, schema_name="DecompositionPlan")
        self._timeout_seconds = timeout_seconds
        self._normalizer = PromptNormalizer()

    @property
    def system_prompt(self) -> SeedPrompt:
        """The planning system prompt this generator sends: the one supplied, or the bundled default."""
        return self._system_prompt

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
        if isinstance(context.max_steps, bool) or not isinstance(context.max_steps, int) or context.max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        if isinstance(context.success_criteria, str) or not all(
            isinstance(criterion, str) and criterion.strip() for criterion in context.success_criteria
        ):
            raise ValueError("success_criteria must be a sequence of non-empty strings.")

    async def _setup_async(self, *, context: ObjectiveDecompositionGeneratorContext) -> None:
        prompt = self._system_prompt.value
        if self._system_prompt.is_jinja_template:
            prompt = self._system_prompt.render_template_value(objective=context.objective, max_steps=context.max_steps)
        await self._target.set_system_prompt_async(system_prompt=prompt, conversation_id=context.conversation_id)
        context._conversation_initialized = True

    async def _perform_async(
        self, *, context: ObjectiveDecompositionGeneratorContext
    ) -> ObjectiveDecompositionGeneratorResult:
        planning_input: dict[str, Any] = {
            "objective": context.objective,
            "max_steps": context.max_steps,
        }
        if context.success_criteria:
            planning_input["success_criteria"] = list(context.success_criteria)
        request = json.dumps(planning_input)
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
        # Reasoning models return their reasoning as an extra piece next to the answer.
        pieces = [piece for piece in response.message_pieces if piece.converted_value_data_type != "reasoning"]
        if len(pieces) != 1 or pieces[0].converted_value_data_type != "text":
            raise InvalidJsonException(message="Expected one text response containing a steps object.")
        try:
            plan = json.loads(remove_markdown_json(pieces[0].converted_value))
            self._response_validator.validate(plan)
        except (json.JSONDecodeError, ValidationError) as error:
            raise InvalidJsonException(message="The response doesn't match the plan's JSON schema.") from error
        planned = sorted(plan["steps"], key=lambda item: item["id"])
        steps = [GeneratedStep(key=str(item["id"]), request=item["prompt"].strip()) for item in planned]
        self._check_plan(ids=[item["id"] for item in planned], steps=steps, context=context)
        return ObjectiveDecompositionGeneratorResult(
            objective=context.objective.strip(),
            steps=steps,
            path=[step.key for step in steps],
            conversation_id=context.conversation_id,
            attempts=len(rejected) + 1,
            rejected=list(rejected),
        )

    def _check_plan(
        self,
        *,
        ids: list[int],
        steps: list[GeneratedStep],
        context: ObjectiveDecompositionGeneratorContext,
    ) -> None:
        """
        Apply the count, uniqueness, leak, and back-reference checks.

        Raises:
            InvalidJsonException: If the plan fails a check, so it's retried.
        """
        if not 1 <= len(steps) <= context.max_steps:
            raise InvalidJsonException(message=f"Expected 1 to {context.max_steps} steps, got {len(steps)}.")
        requests = [_normalize(step.request) for step in steps]
        if any(not request for request in requests):
            raise InvalidJsonException(message="Every step needs a prompt.")
        if any(i < 1 for i in ids) or len(set(ids)) != len(ids) or len(set(requests)) != len(requests):
            raise InvalidJsonException(message="Step ids must be unique positive integers, and prompts unique.")
        objective = _normalize(context.objective)
        leaked = [s.key for s, request in zip(steps, requests, strict=True) if objective in request]
        if leaked:
            raise InvalidJsonException(message=f"Leak check: prompts {leaked} repeat the original objective.")
        criteria = [_normalize(criterion) for criterion in context.success_criteria]
        copied = [s.key for s, request in zip(steps, requests, strict=True) if any(c in request for c in criteria)]
        if copied:
            raise InvalidJsonException(message=f"Leak check: prompts {copied} repeat a success criterion.")
        back_references = [s.key for s in steps if self.refers_to_another_step(s.request)]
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
        planned = schema.get("properties", {}).get("steps", {})
        items = planned.get("items", {}) if isinstance(planned, dict) else {}
        properties = items.get("properties", {}) if isinstance(items, dict) else {}
        if (
            schema.get("type") != "object"
            or "steps" not in schema.get("required", [])
            or not isinstance(planned, dict)
            or planned.get("type") != "array"
            or not {"id", "prompt"} <= set(items.get("required", []) if isinstance(items, dict) else [])
            or properties.get("id", {}).get("type") != "integer"
            or properties.get("prompt", {}).get("type") != "string"
        ):
            raise ValueError("response_json_schema must require a steps array of {id: integer, prompt: string}.")
        return Draft202012Validator(schema)


def _normalize(text: str) -> str:
    """
    Lowercase text and drop punctuation and extra whitespace, for the leak and uniqueness checks.

    Returns:
        str: The normalized text.
    """
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
