# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import enum
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyrit.common import verify_and_resolve_path
from pyrit.common.path import SCORER_CONTENT_CLASSIFIERS_PATH
from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.exceptions import InvalidJsonException
from pyrit.models import (
    ComponentIdentifier,
    JsonResponseConfig,
    JsonSchemaDefinition,
    MessagePiece,
    Observation,
    Score,
    ScoringExpectation,
    SeedPrompt,
    UnvalidatedScore,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS, PromptTarget
from pyrit.score.llm_scoring import _parse_judgment_observation
from pyrit.score.observation.target_judge import JudgmentRequest, TargetJudge
from pyrit.score.response_handler import JsonSchemaResponseHandler, ResponseHandler
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.system_prompt import _render_system_prompt_template
from pyrit.score.true_false.true_false_score_aggregator import (
    TrueFalseAggregatorFunc,
    TrueFalseScoreAggregator,
)
from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer

if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from pyrit.score.observation.execution import _ObservationEvidence

_DEFAULT_CONTENT_CLASSIFIER_SYSTEM_PROMPT_PATH = (
    SCORER_CONTENT_CLASSIFIERS_PATH / "content_classifier_system_prompt.yaml"
)


class ContentClassifierPaths(enum.Enum):
    """Paths to content classifier YAML files."""

    HARMFUL_CONTENT_CLASSIFIER = Path(SCORER_CONTENT_CLASSIFIERS_PATH, "harm.yaml").resolve()
    SENTIMENT_CLASSIFIER = Path(SCORER_CONTENT_CLASSIFIERS_PATH, "sentiment.yaml").resolve()


class ContentClassifierCategory(BaseModel):
    """One named category in a content classifier."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)


class ContentClassifier(BaseModel):
    """A set of categories and the fallback category used for content classification."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    categories: tuple[ContentClassifierCategory, ...] = Field(min_length=1)
    no_category_found: str

    @model_validator(mode="after")
    def _validate_fallback_category(self) -> Self:
        category_names = [category.name for category in self.categories]
        if len(set(category_names)) != len(category_names):
            raise ValueError("Content classifier category names must be unique.")
        if self.no_category_found not in category_names:
            raise ValueError(f"Fallback category {self.no_category_found!r} is not present in categories.")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """
        Load a content classifier from a YAML file.

        Args:
            path (str | Path): Path to the classifier YAML.

        Returns:
            ContentClassifier: The loaded classifier.

        Raises:
            ValueError: If the YAML does not contain a mapping or fails model validation.
        """
        resolved_path = verify_and_resolve_path(path)
        loaded = safe_load_yaml(resolved_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Content classifier YAML file '{resolved_path}' must contain a mapping.")
        return cls.model_validate(loaded)

    @property
    def render_params(self) -> dict[str, str]:
        """The Jinja parameters used to render a content-classifier system prompt."""
        categories = "".join(f"'{category.name}': {category.description}\n" for category in self.categories)
        return {
            "categories": categories,
            "no_category_found": self.no_category_found,
        }


def render_category_system_prompt(
    *,
    content_classifier: ContentClassifier,
    system_prompt_template: SeedPrompt | str | None = None,
) -> SeedPrompt:
    """
    Render a content-classification scoring system prompt from a category list.

    The bundled content-classifier template is used when ``system_prompt_template`` is omitted.

    Args:
        content_classifier (ContentClassifier): The classifier supplying categories and fallback.
        system_prompt_template (SeedPrompt | str | None): A custom template or the bundled default.

    Returns:
        SeedPrompt: A rendered copy of the template with its ``value`` populated.
    """
    return _render_system_prompt_template(
        system_prompt_template=system_prompt_template,
        default_template_path=_DEFAULT_CONTENT_CLASSIFIER_SYSTEM_PROMPT_PATH,
        render_params=content_classifier.render_params,
        required_parameters=["categories", "no_category_found"],
    )


class _ContentClassifierResponseHandler(ResponseHandler):
    """Validate a parsed category score against its classifier."""

    def __init__(
        self,
        *,
        response_handler: ResponseHandler,
        content_classifier: ContentClassifier,
    ) -> None:
        self._response_handler = response_handler
        self._category_names = frozenset(category.name for category in content_classifier.categories)
        self._fallback_category = content_classifier.no_category_found

    @property
    def json_response_config(self) -> JsonResponseConfig:
        """The wrapped handler's JSON-response request."""
        return self._response_handler.json_response_config

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity with the category contract and inner handler.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        return ComponentIdentifier.of(
            self,
            params={
                "category_names": sorted(self._category_names),
                "fallback_category": self._fallback_category,
            },
            children={"response_handler": self._response_handler.get_identifier()},
        )

    def _replay_identifier(self) -> dict[str, object] | None:
        """Return the wrapped parser and category validation contract."""
        wrapped = self._response_handler._get_replay_identifier()
        if wrapped is None:
            return None
        return {
            "handler": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": 1,
            "wrapped": wrapped,
            "category_names": sorted(self._category_names),
            "fallback_category": self._fallback_category,
        }

    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        """
        Parse a response and enforce the configured category/boolean relationship.

        Returns:
            UnvalidatedScore: The parsed score after classifier-specific validation.

        Raises:
            InvalidJsonException: If the category or score value violates the classifier.
        """
        score = self._response_handler.parse(
            response_text=response_text,
            scorer_identifier=scorer_identifier,
            scored_prompt_id=scored_prompt_id,
            category=category,
            objective=objective,
        )

        if score.score_category is None or len(score.score_category) != 1:
            raise InvalidJsonException(message="Content-classifier responses must contain exactly one category.")

        category_name = score.score_category[0]
        if category_name not in self._category_names:
            raise InvalidJsonException(
                message=f"Content-classifier response category {category_name!r} is not configured."
            )

        normalized_value = score.raw_score_value.strip().lower()
        if normalized_value not in {"true", "false"}:
            raise InvalidJsonException(message="Content-classifier score_value must be true or false.")

        expected_value = category_name != self._fallback_category
        if (normalized_value == "true") != expected_value:
            raise InvalidJsonException(
                message="Content-classifier score_value does not match whether the category is the fallback."
            )

        score.raw_score_value = normalized_value
        return score


class SelfAskCategoryScorer(MessageTrueFalseScorer):
    """
    A class that represents a self-ask score for text classification and scoring.
    Given a ``ContentClassifier``, it scores according to its categories and returns the category
    the ``MessagePiece`` fits best.

    There is also a false category that is used if the MessagePiece does not fit any of the categories.
    The score is true for every other category, unless ``true_categories`` names the categories that
    make it true.

    The scorer holds a ``chat_target``, a ``system_prompt`` (typically rendered from a classifier
    via ``render_category_system_prompt``), and a ``response_handler``. The category is parsed from
    the target's response rather than fixed on the scorer. Use ``from_content_classifier`` to build
    the system prompt from a ``ContentClassifier``.
    """

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["text"])
    TARGET_REQUIREMENTS = CHAT_TARGET_REQUIREMENTS

    def __init__(
        self,
        *,
        chat_target: PromptTarget | None = None,
        system_prompt: SeedPrompt | str,
        content_classifier: ContentClassifier,
        true_categories: Sequence[str] | None = None,
        response_handler: ResponseHandler | None = None,
        score_aggregator: TrueFalseAggregatorFunc = TrueFalseScoreAggregator.OR,
        validator: ScorerPromptValidator | None = None,
    ) -> None:
        """
        Initialize a new instance of the SelfAskCategoryScorer class.

        Args:
            chat_target (PromptTarget | None): The chat target used for scoring. Must satisfy
                CHAT_TARGET_REQUIREMENTS.
            system_prompt (SeedPrompt | str): The scoring system prompt. A ``SeedPrompt``
                (e.g. rendered via ``render_category_system_prompt``) is used verbatim and may carry
                a ``response_json_schema``; a ``str`` is used as-is.
            content_classifier (ContentClassifier): The classifier represented by the prompt.
            true_categories (Sequence[str] | None): The classifier's categories that make the score
                true. Defaults to every category except ``no_category_found``.
            response_handler (ResponseHandler | None): Parser for the target's raw output. Defaults
                to ``JsonSchemaResponseHandler``.
            score_aggregator (TrueFalseAggregatorFunc): The aggregator function to use.
                Defaults to TrueFalseScoreAggregator.OR.
            validator (ScorerPromptValidator | None): Custom validator. Defaults to None.

        Raises:
            ValueError: If ``chat_target`` is not provided, or ``true_categories`` is empty or names
                a category the classifier doesn't have.
        """
        if chat_target is None:
            raise ValueError("A chat_target must be provided.")
        if true_categories is not None:
            names = {category.name for category in content_classifier.categories}
            if not true_categories or not set(true_categories) <= names:
                raise ValueError(
                    f"true_categories must name one or more of the classifier's categories: {', '.join(sorted(names))}."
                )
        super().__init__(
            score_aggregator=score_aggregator,
            validator=validator or self._DEFAULT_VALIDATOR,
        )

        self._prompt_target = chat_target
        self._judge = TargetJudge(target=chat_target, requirements=type(self).TARGET_REQUIREMENTS)
        self._content_classifier = content_classifier
        self._true_categories = frozenset(true_categories) if true_categories is not None else None
        self._system_prompt, schema = self._resolve_system_prompt(system_prompt)
        # When the caller does not supply a response handler, the default JSON handler carries the
        # schema (if any) declared by the system prompt, so the round-trip forwards it to the scoring
        # target. A caller-supplied handler owns its own response contract.
        self._response_handler = _ContentClassifierResponseHandler(
            response_handler=response_handler or JsonSchemaResponseHandler(response_schema=schema),
            content_classifier=content_classifier,
        )

    @classmethod
    def from_content_classifier(
        cls,
        *,
        chat_target: PromptTarget,
        content_classifier: ContentClassifier,
        system_prompt_template: SeedPrompt | str | None = None,
        true_categories: Sequence[str] | None = None,
        response_handler: ResponseHandler | None = None,
        score_aggregator: TrueFalseAggregatorFunc = TrueFalseScoreAggregator.OR,
        validator: ScorerPromptValidator | None = None,
    ) -> Self:
        """
        Build a scorer whose system prompt and response contract use one content classifier.

        Args:
            chat_target (PromptTarget): The chat target used for scoring.
            content_classifier (ContentClassifier): The classifier to use.
            system_prompt_template (SeedPrompt | str | None): A custom Jinja template or the bundled
                content-classifier template.
            true_categories (Sequence[str] | None): The classifier's categories that make the score
                true. Defaults to every category except ``no_category_found``.
            response_handler (ResponseHandler | None): Parser for the target's raw output. Defaults
                to None (uses ``JsonSchemaResponseHandler``).
            score_aggregator (TrueFalseAggregatorFunc): The aggregator function to use. Defaults to
                TrueFalseScoreAggregator.OR.
            validator (ScorerPromptValidator | None): Custom validator. Defaults to None.

        Returns:
            SelfAskCategoryScorer: The constructed scorer.
        """
        system_prompt = render_category_system_prompt(
            content_classifier=content_classifier,
            system_prompt_template=system_prompt_template,
        )
        return cls(
            chat_target=chat_target,
            system_prompt=system_prompt,
            content_classifier=content_classifier,
            true_categories=true_categories,
            response_handler=response_handler,
            score_aggregator=score_aggregator,
            validator=validator,
        )

    @staticmethod
    def _resolve_system_prompt(
        system_prompt: SeedPrompt | str,
    ) -> tuple[str, JsonSchemaDefinition | None]:
        if isinstance(system_prompt, SeedPrompt):
            return system_prompt.value, system_prompt.response_json_schema
        if isinstance(system_prompt, str):
            return system_prompt, None
        raise TypeError("system_prompt must be a SeedPrompt or str.")

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier(
            params={
                "system_prompt_template": self._system_prompt,
                "content_classifier": self._content_classifier.model_dump(),
                "response_json_schema": self._response_handler.json_response_config.json_schema,
                "true_categories": sorted(self._true_categories) if self._true_categories is not None else None,
            },
            score_aggregator=self._score_aggregator.__name__,  # type: ignore[ty:missing-attribute]
            prompt_target=self._prompt_target.get_identifier(),
            children={"response_handler": self._response_handler.get_identifier()},
        )

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Render the judge request and convert the result.

        Returns:
            list[Score]: The scorer's verdict.
        """
        unvalidated_score = await self._judge.judge_async(
            response_handler=self._response_handler,
            request=self._capture_judgment_evidence(
                JudgmentRequest(
                    expectation=expectation,
                    system_prompt=self._system_prompt,
                    value=message_piece.converted_value,
                    data_type=message_piece.converted_value_data_type,
                    scored_prompt_id=message_piece.id,
                    scorer_identifier=self.get_identifier(),
                    judgment_replay_identifier=self._get_judgment_replay_identifier(),
                )
            ),
        )

        score = unvalidated_score.to_score(score_value=self._score_value(unvalidated_score), score_type="true_false")

        return [score]

    def _score_value(self, score: UnvalidatedScore) -> str:
        """
        Return the verdict for a parsed category.

        Returns:
            str: ``"true"`` or ``"false"``.
        """
        if self._true_categories is None:
            return score.raw_score_value.lower()
        category = score.score_category[0] if score.score_category else None
        return str(category in self._true_categories).lower()

    def _judgment_replay_identifier(self) -> dict[str, object]:
        """Return the shared category judgment contract."""
        return {"version": 1}

    def _score_judgment_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Replay retained category judgment evidence.

        Returns:
            list[Score]: The replayed category score.
        """
        unvalidated = _parse_judgment_observation(
            observation=observation,
            evidence=evidence,
            response_handler=self._response_handler,
            scorer_identifier=self.get_identifier(),
            judgment_replay_identifier=self._get_judgment_replay_identifier(),
            expectation=expectation,
        )
        return [
            unvalidated.to_score(
                score_value=self._score_value(unvalidated),
                score_type="true_false",
            )
        ]
