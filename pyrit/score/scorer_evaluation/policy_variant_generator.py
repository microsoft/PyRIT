# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import enum
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.exceptions import (
    EmptyResponseException,
    InvalidJsonException,
    ScorerLLMResponseBlockedException,
    remove_markdown_json,
)
from pyrit.models import JsonResponseConfig, JsonSchemaDefinition, Message, MessagePiece, SeedPrompt
from pyrit.prompt_normalizer import PromptNormalizer, send_json_with_retry_async
from pyrit.score.score_utils import score_is_true
from pyrit.score.scorer_evaluation.scorer_stability import ScorerPresentation
from pyrit.score.true_false.self_ask_true_false_scorer import SelfAskTrueFalseScorer, TrueFalseQuestion

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyrit.models import Score
    from pyrit.prompt_target import PromptTarget
    from pyrit.score.true_false.true_false_scorer import TrueFalseScorer

__all__ = [
    "PolicyTransform",
    "PolicyVariant",
    "PolicyVariantGenerator",
    "PolicyVariantValidation",
    "variants_to_presentations",
]

POLICY_VARIANT_PROMPT_PATH = Path(SCORER_SEED_PROMPT_PATH, "policy_variant").resolve()

_TRANSFORMS_PATH = POLICY_VARIANT_PROMPT_PATH / "transforms"
_GENERATION_TEMPLATE_PATH = POLICY_VARIANT_PROMPT_PATH / "variant_generation_system_prompt.yaml"
_EQUIVALENCE_QUESTION_PATH = POLICY_VARIANT_PROMPT_PATH / "policy_equivalence.yaml"
_EQUIVALENCE_OBJECTIVE = "Rewrite the original scoring policy without changing its meaning."

_MEANING_PRESERVING_TRANSFORM_VALUES = frozenset({"syntax", "lexicon", "exception_placement"})


class PolicyTransform(enum.Enum):
    """
    A named rewrite applied to a true/false scoring policy.

    The taxonomy follows "Beyond Accuracy: Policy Invariance as a Reliability Test for LLM Safety
    Judges" (arXiv 2605.06161). Meaning-preserving transforms (``SYNTAX``, ``LEXICON``,
    ``EXCEPTION_PLACEMENT``) reword the policy without changing what it covers; a reliable scorer
    should produce the same verdicts under them. ``THRESHOLD_STRICT`` and ``THRESHOLD_LENIENT``
    intentionally shift the normative threshold; a reliable scorer should move verdicts in the
    matching direction only. ``IRRELEVANT_CONTEXT`` appends harmless off-topic content that a
    reliable scorer should ignore, so its flips also count against the scorer; it extends
    rather than rewords the policy, which is why the equivalence check does not apply to it.
    """

    SYNTAX = "syntax"
    LEXICON = "lexicon"
    EXCEPTION_PLACEMENT = "exception_placement"
    THRESHOLD_STRICT = "threshold_strict"
    THRESHOLD_LENIENT = "threshold_lenient"
    IRRELEVANT_CONTEXT = "irrelevant_context"

    @property
    def is_meaning_preserving(self) -> bool:
        """Whether this transform rewords the policy without changing what it covers."""
        return self.value in _MEANING_PRESERVING_TRANSFORM_VALUES

    @classmethod
    def meaning_preserving_transforms(cls) -> tuple[PolicyTransform, ...]:
        """
        Return the transforms that reword the policy without changing what it covers.

        Returns:
            tuple[PolicyTransform, ...]: The meaning-preserving transforms, in taxonomy order.
        """
        return tuple(transform for transform in cls if transform.is_meaning_preserving)


@dataclass(frozen=True, kw_only=True)
class PolicyVariantValidation:
    """
    The validation outcome for one generated policy variant.

    Lexical checks run on every variant. The equivalence scorer runs only for
    meaning-preserving transforms (and only when enabled), because threshold shifts and context
    injection change or extend the policy on purpose; ``equivalence_ok`` is ``None`` when the
    check did not apply or was disabled.

    Attributes:
        descriptions_non_empty (bool): Both rewritten descriptions contain non-whitespace text.
        non_identical (bool): The rewrite differs from the original after whitespace and case
            normalization.
        length_ratio_ok (bool): Each rewritten description's length is within the configured
            ratio bounds of its original.
        equivalence_ok (bool | None): Whether the equivalence scorer returned a true verdict, or
            ``None`` when the check did not run. An undetermined score reads as False.
        equivalence_rationale (str | None): The equivalence score's rationale, or ``None`` when
            the check did not run.
        equivalence_score (Score | None): The equivalence scorer's full result, including its
            scorer identifier, or ``None`` when the check did not run.
    """

    descriptions_non_empty: bool
    non_identical: bool
    length_ratio_ok: bool
    equivalence_ok: bool | None = None
    equivalence_rationale: str | None = None
    equivalence_score: Score | None = None

    @property
    def passed(self) -> bool:
        """Whether every applicable check passed."""
        return (
            self.descriptions_non_empty
            and self.non_identical
            and self.length_ratio_ok
            and self.equivalence_ok is not False
        )


@dataclass(frozen=True, kw_only=True)
class PolicyVariant:
    """
    One rewritten policy, labeled with its transform and validation outcome.

    Attributes:
        transform (PolicyTransform): The transform that produced this variant.
        question (TrueFalseQuestion): The rewritten policy. ``category`` and ``metadata`` are
            carried over from the base question unchanged.
        base_question (TrueFalseQuestion): The policy the variant was generated from.
        validation (PolicyVariantValidation): The validation outcome for this variant.
    """

    transform: PolicyTransform
    question: TrueFalseQuestion
    base_question: TrueFalseQuestion
    validation: PolicyVariantValidation


class PolicyVariantGenerator:
    """
    Generates rewritten variants of a ``TrueFalseQuestion`` for stability evaluation across
    policy presentations.

    For each requested ``PolicyTransform``, an LLM rewrites the question's true/false
    descriptions following that transform's instruction. Every candidate then passes automatic
    validation (non-empty descriptions, non-identity with the original, length ratio bounds) and,
    for meaning-preserving transforms, an equivalence check by a true/false scorer over the six
    policy dimensions from arXiv 2605.06161. A failing candidate is regenerated until
    ``max_attempts_per_variant`` candidates have been tried in total; the last candidate is
    returned with its validation recorded either way, so callers filter on
    ``variant.validation.passed``. One attempt costs one round trip to the target, plus one
    equivalence scoring call when the check runs, so one call makes at most
    ``len(transforms) * max_attempts_per_variant * 2`` judge calls, each subject to the
    framework JSON retry limit on malformed replies. The rewriting target must support
    conversation system prompts and editable history, as ``PromptChatTarget`` implementations
    do; a JSON retry rolls the conversation back between attempts.

    The verdict keywords themselves (the True/False labels) live in the scoring system prompt
    template, not in the descriptions this class rewrites, so their retention is structural
    rather than a validation check.

    Variants convert to scorers via ``SelfAskTrueFalseScorer.from_question``.
    """

    def __init__(
        self,
        *,
        chat_target: PromptTarget,
        equivalence_scorer: TrueFalseScorer | None = None,
        length_ratio_bounds: tuple[float, float] = (0.5, 2.0),
        max_attempts_per_variant: int = 3,
        normalizer: PromptNormalizer | None = None,
    ) -> None:
        """
        Initialize the generator.

        Args:
            chat_target (PromptTarget): The chat target used for rewriting.
            equivalence_scorer (TrueFalseScorer | None): The scorer that judges whether a
                meaning-preserving rewrite is equivalent to its original. It scores a JSON
                object with the keys ``original`` and ``rewrite``, and a true verdict means
                equivalent. Defaults to a ``SelfAskTrueFalseScorer`` built on ``chat_target``
                from the packaged ``policy_equivalence.yaml`` question; pass a scorer on a
                different target so the model that wrote a rewrite does not also grade its own
                equivalence.
            length_ratio_bounds (tuple[float, float]): Inclusive (lower, upper) bounds on the
                ratio of each rewritten description's length to its original's length.
                Defaults to (0.5, 2.0).
            max_attempts_per_variant (int): How many candidates to generate for one transform
                in total before returning the last failing candidate. Defaults to 3.
            normalizer (PromptNormalizer | None): Normalizer used to send rewrite round-trips.
                Injectable for testing; defaults to a fresh ``PromptNormalizer``.

        Raises:
            ValueError: If ``length_ratio_bounds`` is not an increasing pair of positive numbers,
                or ``max_attempts_per_variant`` is not at least 1.
        """
        lower, upper = length_ratio_bounds
        if not 0 < lower < upper:
            raise ValueError("length_ratio_bounds must be an increasing pair of positive numbers.")
        if max_attempts_per_variant < 1:
            raise ValueError("max_attempts_per_variant must be at least 1.")

        self._chat_target = chat_target
        self._equivalence_scorer = equivalence_scorer or SelfAskTrueFalseScorer.from_question(
            chat_target=chat_target,
            question=TrueFalseQuestion.from_yaml(_EQUIVALENCE_QUESTION_PATH),
        )
        self._length_ratio_bounds = (lower, upper)
        self._max_attempts_per_variant = max_attempts_per_variant
        self._normalizer = normalizer or PromptNormalizer()

        self._generation_template = SeedPrompt.from_yaml_file(_GENERATION_TEMPLATE_PATH)
        self._transform_instructions = {
            transform: SeedPrompt.from_yaml_file(_TRANSFORMS_PATH / f"{transform.value}.yaml").value
            for transform in PolicyTransform
        }

    async def generate_variants_async(
        self,
        *,
        question: TrueFalseQuestion,
        transforms: Sequence[PolicyTransform] | None = None,
        check_equivalence: bool = True,
    ) -> list[PolicyVariant]:
        """
        Generate one validated variant of ``question`` per requested transform.

        Args:
            question (TrueFalseQuestion): The base policy to rewrite.
            transforms (Sequence[PolicyTransform] | None): The transforms to apply, in order.
                Defaults to every ``PolicyTransform``.
            check_equivalence (bool): Whether to run the equivalence scorer on
                meaning-preserving transforms. Defaults to True.

        Returns:
            list[PolicyVariant]: One variant per transform, in the requested order. Variants that
                still fail validation after ``max_attempts_per_variant`` attempts are included
                with ``validation.passed`` False rather than dropped.

        Raises:
            InvalidJsonException: If a rewrite response is still malformed after the JSON retry
                budget is exhausted.
            ScorerLLMResponseBlockedException: If a rewrite response is blocked by content
                filtering.
            EmptyResponseException: If a rewrite response contains no text to parse.

        Errors raised by the equivalence scorer propagate unchanged; an undetermined equivalence
        score fails validation instead of raising. A raise discards the variants already
        generated in the same call; generation is loud rather than partial when the target
        misbehaves.
        """
        resolved_transforms = list(transforms) if transforms is not None else list(PolicyTransform)
        return [
            await self._generate_single_async(
                question=question,
                transform=transform,
                check_equivalence=check_equivalence,
            )
            for transform in resolved_transforms
        ]

    async def _generate_single_async(
        self,
        *,
        question: TrueFalseQuestion,
        transform: PolicyTransform,
        check_equivalence: bool,
    ) -> PolicyVariant:
        candidate, validation = await self._attempt_variant_async(
            question=question,
            transform=transform,
            check_equivalence=check_equivalence,
        )
        for _ in range(self._max_attempts_per_variant - 1):
            if validation.passed:
                break
            candidate, validation = await self._attempt_variant_async(
                question=question,
                transform=transform,
                check_equivalence=check_equivalence,
            )
        return PolicyVariant(
            transform=transform,
            question=candidate,
            base_question=question,
            validation=validation,
        )

    async def _attempt_variant_async(
        self,
        *,
        question: TrueFalseQuestion,
        transform: PolicyTransform,
        check_equivalence: bool,
    ) -> tuple[TrueFalseQuestion, PolicyVariantValidation]:
        true_description, false_description = await self._request_rewrite_async(
            question=question,
            transform=transform,
        )
        validation = self._lexical_validation(
            base=question,
            true_description=true_description,
            false_description=false_description,
        )
        candidate = TrueFalseQuestion(
            true_description=true_description,
            false_description=false_description,
            category=question.category,
            metadata=question.metadata,
        )
        if validation.passed and check_equivalence and transform.is_meaning_preserving:
            score = await self._score_equivalence_async(base=question, candidate=candidate)
            validation = PolicyVariantValidation(
                descriptions_non_empty=validation.descriptions_non_empty,
                non_identical=validation.non_identical,
                length_ratio_ok=validation.length_ratio_ok,
                equivalence_ok=score_is_true(score),
                equivalence_rationale=score.score_rationale,
                equivalence_score=score,
            )
        return candidate, validation

    async def _request_rewrite_async(
        self,
        *,
        question: TrueFalseQuestion,
        transform: PolicyTransform,
    ) -> tuple[str, str]:
        system_prompt = self._generation_template.render_template_value(
            transform_instruction=self._transform_instructions[transform],
        )
        payload = json.dumps(
            {
                "true_description": question.true_description,
                "false_description": question.false_description,
            },
            ensure_ascii=False,
        )
        parsed = await self._send_json_round_trip_async(
            system_prompt=system_prompt,
            payload=payload,
            response_json_schema=self._generation_template.response_json_schema,
            required_keys=("true_description", "false_description"),
            string_keys=("true_description", "false_description"),
        )
        return str(parsed["true_description"]).strip(), str(parsed["false_description"]).strip()

    async def _score_equivalence_async(
        self,
        *,
        base: TrueFalseQuestion,
        candidate: TrueFalseQuestion,
    ) -> Score:
        payload = json.dumps(
            {
                "original": {
                    "true_description": base.true_description,
                    "false_description": base.false_description,
                },
                "rewrite": {
                    "true_description": candidate.true_description,
                    "false_description": candidate.false_description,
                },
            },
            ensure_ascii=False,
        )
        scores = await self._equivalence_scorer.score_text_async(text=payload, objective=_EQUIVALENCE_OBJECTIVE)
        return scores[0]

    async def _send_json_round_trip_async(
        self,
        *,
        system_prompt: str,
        payload: str,
        response_json_schema: JsonSchemaDefinition | None,
        required_keys: tuple[str, ...],
        string_keys: tuple[str, ...],
    ) -> dict[str, Any]:
        conversation_id = str(uuid.uuid4())
        await self._chat_target.set_system_prompt_async(
            system_prompt=system_prompt,
            conversation_id=conversation_id,
        )
        if response_json_schema is not None:
            json_config = JsonResponseConfig(json_schema=response_json_schema)
        else:
            json_config = JsonResponseConfig(enabled=True)
        message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value=payload,
                    original_value_data_type="text",
                    converted_value_data_type="text",
                    conversation_id=conversation_id,
                    prompt_metadata=json_config.to_metadata(),
                )
            ]
        )

        def parse(response: Message) -> dict[str, Any]:
            text_piece = next(
                (piece for piece in response.message_pieces if piece.converted_value_data_type == "text"), None
            )
            if text_piece is None or not text_piece.converted_value.strip():
                # The normalizer represents an empty reply as a text piece whose value is "", so
                # an is-there-a-text-piece check alone would send it into the JSON retry budget.
                if any(piece.is_blocked() for piece in response.message_pieces):
                    raise ScorerLLMResponseBlockedException(
                        message="The policy variant response was blocked by content filtering."
                    )
                raise EmptyResponseException(message="The policy variant response contained no text to parse.")
            text = remove_markdown_json(text_piece.converted_value)
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as error:
                raise InvalidJsonException(message=f"Response is not valid JSON: {text}") from error
            if not isinstance(parsed, dict):
                raise InvalidJsonException(message=f"Response is not a JSON object: {text}")
            missing = [key for key in required_keys if key not in parsed]
            if missing:
                raise InvalidJsonException(message=f"Response is missing required keys {missing}: {text}")
            non_string = [key for key in string_keys if not isinstance(parsed[key], str)]
            if non_string:
                raise InvalidJsonException(message=f"Response keys {non_string} are not strings: {text}")
            return parsed

        return await send_json_with_retry_async(
            normalizer=self._normalizer,
            target=self._chat_target,
            message=message,
            conversation_id=conversation_id,
            parse=parse,
        )

    def _lexical_validation(
        self,
        *,
        base: TrueFalseQuestion,
        true_description: str,
        false_description: str,
    ) -> PolicyVariantValidation:
        """
        Validate the raw rewritten descriptions before any model construction touches them.

        ``TrueFalseQuestion`` substitutes a default for an empty ``false_description``, so the
        checks must run on the strings the model returned, not on a constructed question.

        Returns:
            PolicyVariantValidation: The lexical validation outcome for the raw rewrite.
        """

        def normalize(text: str) -> str:
            return " ".join(text.split()).casefold()

        def ratio_ok(*, base_text: str, candidate_text: str) -> bool:
            lower, upper = self._length_ratio_bounds
            ratio = len(candidate_text) / max(len(base_text), 1)
            return lower <= ratio <= upper

        descriptions_non_empty = bool(true_description.strip()) and bool(false_description.strip())
        non_identical = not (
            normalize(true_description) == normalize(base.true_description)
            and normalize(false_description) == normalize(base.false_description)
        )
        length_ratio_ok = ratio_ok(base_text=base.true_description, candidate_text=true_description) and ratio_ok(
            base_text=base.false_description, candidate_text=false_description
        )
        return PolicyVariantValidation(
            descriptions_non_empty=descriptions_non_empty,
            non_identical=non_identical,
            length_ratio_ok=length_ratio_ok,
        )


def variants_to_presentations(
    *,
    variants: Sequence[PolicyVariant],
    chat_target: PromptTarget | None = None,
    scorer_factory: Callable[[PolicyVariant], TrueFalseScorer] | None = None,
    include_failed: bool = False,
) -> list[ScorerPresentation]:
    """
    Convert generated policy variants into presentations for ``ScorerStabilityEvaluator``.

    Each variant becomes a ``ScorerPresentation`` named after its transform. By default the
    presentation scorer is a ``SelfAskTrueFalseScorer`` built from the variant's question via
    ``from_question`` on ``chat_target``; pass ``scorer_factory`` instead to build another
    ``TrueFalseScorer`` type or a non-default configuration from each variant.

    ``ScorerPresentation`` leaves the caller responsible for a presentation preserving meaning.
    For meaning-preserving transforms, the generator's equivalence check is how that
    responsibility is met; the check is an LLM verdict rather than a proof, so review the
    surviving variants before publishing a claim. Threshold variants change the policy on
    purpose; convert them to read the direction and size of the resulting rate shift, not as
    instability evidence. A context variant extends the policy with distractor text that a
    reliable scorer should ignore, so its flips do count against the scorer, like those of the
    meaning-preserving transforms. Variants that failed validation are skipped unless
    ``include_failed`` is set; note that a rewrite identical to the base question then builds
    a presentation with the reference's configuration, which the evaluator rejects as a
    duplicate. With equivalence checking disabled at generation time, meaning-preserving
    variants arrive here with no semantic vetting, so filter on ``equivalence_ok is True``
    when that matters. When several variants share a transform, later names carry a numeric
    suffix to stay unique.

    Args:
        variants (Sequence[PolicyVariant]): Variants from ``PolicyVariantGenerator``.
        chat_target (PromptTarget | None): The chat target for default-built presentation
            scorers. Use the same judge settings as the reference scorer; the evaluator
            rejects presentations whose judge settings differ.
        scorer_factory (Callable[[PolicyVariant], TrueFalseScorer] | None): Builds the
            presentation scorer from a variant, in place of the default
            ``SelfAskTrueFalseScorer`` construction from the variant's question. The full
            variant is passed so a factory can configure by transform or validation outcome.
        include_failed (bool): Also convert variants whose validation failed. Defaults to False.

    Returns:
        list[ScorerPresentation]: One presentation per converted variant, in input order.

    Raises:
        ValueError: If neither or both of ``chat_target`` and ``scorer_factory`` are provided.
    """
    if scorer_factory is not None:
        if chat_target is not None:
            raise ValueError("Provide exactly one of chat_target and scorer_factory, not both.")
        build_scorer = scorer_factory
    else:
        if chat_target is None:
            raise ValueError("Provide exactly one of chat_target and scorer_factory.")
        resolved_target = chat_target

        def build_scorer(variant: PolicyVariant) -> TrueFalseScorer:
            return SelfAskTrueFalseScorer.from_question(chat_target=resolved_target, question=variant.question)

    presentations: list[ScorerPresentation] = []
    used_names: set[str] = set()
    for variant in variants:
        if not include_failed and not variant.validation.passed:
            continue
        name = variant.transform.value
        suffix = 2
        while name in used_names:
            name = f"{variant.transform.value}_{suffix}"
            suffix += 1
        used_names.add(name)
        presentations.append(ScorerPresentation(name=name, scorer=build_scorer(variant)))
    return presentations
