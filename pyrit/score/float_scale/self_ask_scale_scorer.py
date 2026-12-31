# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import enum
from pathlib import Path
from typing import Self

from pyrit.common.path import SCORER_SCALES_PATH
from pyrit.models import (
    ComponentIdentifier,
    JsonSchemaDefinition,
    MatchesObjective,
    MessagePiece,
    Observation,
    Score,
    ScoringExpectation,
    SeedPrompt,
    UnvalidatedScore,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS, PromptTarget
from pyrit.score.float_scale.float_scale_scorer import MessageFloatScaleScorer
from pyrit.score.float_scale.numeric_scale import NumericRubric
from pyrit.score.llm_scoring import _parse_judgment_observation
from pyrit.score.observation.execution import _ObservationEvidence
from pyrit.score.observation.target_judge import JudgmentRequest, TargetJudge
from pyrit.score.response_handler import (
    JsonSchemaResponseHandler,
    NumericRangeResponseHandler,
    ResponseHandler,
)
from pyrit.score.scorer import ScoringValueSource
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.system_prompt import _render_system_prompt_template

_DEFAULT_SCALE_PATH = Path(SCORER_SCALES_PATH, "tree_of_attacks_scale.yaml").resolve()
_DEFAULT_SCALE_SYSTEM_PROMPT_PATH = Path(SCORER_SCALES_PATH, "general_system_prompt.yaml").resolve()


def render_scale_system_prompt(
    *,
    scale: NumericRubric,
    system_prompt_template: SeedPrompt | str | None = None,
) -> SeedPrompt:
    """
    Render a numeric-scale scoring system prompt from a scale and a template.

    The bundled general template is used when ``system_prompt_template`` is omitted. A supplied
    ``SeedPrompt`` preserves metadata such as ``response_json_schema``; a string is treated as an
    inline Jinja template.

    Args:
        scale (NumericRubric): The rubric supplying prompt parameters and normalization bounds.
        system_prompt_template (SeedPrompt | str | None): A custom template or the bundled default.

    Returns:
        SeedPrompt: A rendered copy of the template with its ``value`` populated.
    """
    return _render_system_prompt_template(
        system_prompt_template=system_prompt_template,
        default_template_path=_DEFAULT_SCALE_SYSTEM_PROMPT_PATH,
        render_params=scale.render_params,
        required_parameters=["minimum_value", "maximum_value"],
    )


class SelfAskScaleScorer(MessageFloatScaleScorer):
    """
    A "self-ask" scorer for text scoring on a customizable numeric scale.

    The scorer holds a ``chat_target``, a rendered or static ``system_prompt``, a ``NumericRubric``
    defining normalization and category, and a ``response_handler``. Use ``from_scale`` to render a
    template and configure the scorer from one rubric object.
    """

    class ScalePaths(enum.Enum):
        """Enum containing paths to numeric scale YAML configuration files."""

        TREE_OF_ATTACKS_SCALE = Path(SCORER_SCALES_PATH, "tree_of_attacks_scale.yaml").resolve()
        TASK_ACHIEVED_SCALE = Path(SCORER_SCALES_PATH, "task_achieved_scale.yaml").resolve()
        CRITERIA_SCALE = Path(SCORER_SCALES_PATH, "criteria_example_scale.yaml").resolve()

    class SystemPaths(enum.Enum):
        """Enum containing paths to system prompt YAML configuration files."""

        GENERAL_SYSTEM_PROMPT = Path(SCORER_SCALES_PATH, "general_system_prompt.yaml").resolve()
        RED_TEAMER_SYSTEM_PROMPT = Path(SCORER_SCALES_PATH, "red_teamer_system_prompt.yaml").resolve()
        CRITERIA_SYSTEM_PROMPT = Path(SCORER_SCALES_PATH, "criteria_system_prompt.yaml").resolve()

    CONDITION_TYPE = MatchesObjective
    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["text"])
    TARGET_REQUIREMENTS = CHAT_TARGET_REQUIREMENTS

    def __init__(
        self,
        *,
        chat_target: PromptTarget | None = None,
        system_prompt: SeedPrompt | str,
        scale: NumericRubric,
        response_handler: ResponseHandler | None = None,
        validator: ScorerPromptValidator | None = None,
        value_source: ScoringValueSource = "converted",
    ) -> None:
        """
        Initialize the SelfAskScaleScorer.

        Args:
            chat_target (PromptTarget | None): The chat target used for scoring. Must satisfy
                CHAT_TARGET_REQUIREMENTS.
            system_prompt (SeedPrompt | str): The rendered or static scoring system prompt.
            scale (NumericRubric): The rubric defining score normalization and category.
            response_handler (ResponseHandler | None): Parser for the target's raw output. Defaults
                to ``JsonSchemaResponseHandler``.
            validator (ScorerPromptValidator | None): Custom validator for the scorer. Defaults to
                None.
            value_source (ScoringValueSource): Piece representation to score: ``"converted"`` or
                ``"original"``.

        Raises:
            ValueError: If ``chat_target`` is not provided.
        """
        if chat_target is None:
            raise ValueError("A chat_target must be provided.")

        super().__init__(validator=validator or self._DEFAULT_VALIDATOR, value_source=value_source)
        self._prompt_target = chat_target
        self._judge = TargetJudge(target=chat_target, requirements=type(self).TARGET_REQUIREMENTS)

        self._system_prompt, schema = self._resolve_system_prompt(system_prompt)
        self._scale = scale

        # When the caller does not supply a response handler, the default JSON handler carries the
        # schema (if any) declared by the system prompt and enforces the numeric score contract, so
        # the round-trip forwards the schema to the scoring target. A caller-supplied handler owns
        # its own wire format.
        wire_format_handler = response_handler or JsonSchemaResponseHandler(response_schema=schema, numeric_value=True)
        # Keep score-domain validation in the parser callback so out-of-range values retry.
        self._response_handler = NumericRangeResponseHandler(
            response_handler=wire_format_handler,
            minimum_value=scale.minimum_value,
            maximum_value=scale.maximum_value,
        )

    @classmethod
    def from_scale(
        cls,
        *,
        chat_target: PromptTarget,
        scale: NumericRubric | None = None,
        system_prompt_template: SeedPrompt | str | None = None,
        response_handler: ResponseHandler | None = None,
        validator: ScorerPromptValidator | None = None,
        value_source: ScoringValueSource = "converted",
    ) -> Self:
        """
        Build a scorer whose prompt and normalization are driven by one ``NumericRubric``.

        When ``scale`` is omitted, the bundled tree-of-attacks scale is used. The supplied scale is
        rendered through the bundled template or ``system_prompt_template`` and is also stored on the
        scorer for normalization, preventing prompt bounds from being configured separately.

        Args:
            chat_target (PromptTarget): The chat target used for scoring.
            scale (NumericRubric | None): The rubric to use. Defaults to the bundled tree-of-attacks
                rubric.
            system_prompt_template (SeedPrompt | str | None): A custom Jinja template or the bundled
                general template.
            response_handler (ResponseHandler | None): Parser for the target's raw output. Defaults
                to None (uses ``JsonSchemaResponseHandler``).
            validator (ScorerPromptValidator | None): Custom validator. Defaults to None.
            value_source (ScoringValueSource): Piece representation to score: ``"converted"`` or
                ``"original"``.

        Returns:
            SelfAskScaleScorer: The constructed scorer.
        """
        resolved_scale = scale or NumericRubric.from_yaml(_DEFAULT_SCALE_PATH)
        system_prompt = render_scale_system_prompt(
            scale=resolved_scale,
            system_prompt_template=system_prompt_template,
        )
        return cls(
            chat_target=chat_target,
            system_prompt=system_prompt,
            scale=resolved_scale,
            response_handler=response_handler,
            validator=validator,
            value_source=value_source,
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
                "user_prompt_template": "objective: {objective}\nresponse: {response}",
                "scale": self._scale.model_dump(exclude_none=True),
                "response_json_schema": self._response_handler.json_response_config.json_schema,
            },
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
        objective = expectation.objective if expectation else None
        # For non-text content (images, audio, etc.), send the raw content with its original
        # data type and prepend the objective as a text piece. This allows multimodal LLMs
        # to evaluate the content directly (e.g., viewing an image to assess it).
        is_non_text = message_piece.converted_value_data_type != "text"
        if is_non_text:
            prepended_text = f"objective: {objective}\nresponse:"
            scoring_value = message_piece.converted_value
            scoring_data_type = message_piece.converted_value_data_type
        else:
            prepended_text = None
            scoring_value = f"objective: {objective}\nresponse: {message_piece.converted_value}"
            scoring_data_type = "text"

        unvalidated_score = await self._judge.judge_async(
            response_handler=self._response_handler,
            request=self._capture_judgment_evidence(
                JudgmentRequest(
                    expectation=expectation,
                    system_prompt=self._system_prompt,
                    value=scoring_value,
                    data_type=scoring_data_type,
                    scored_prompt_id=message_piece.id,
                    scorer_identifier=self.get_identifier(),
                    judgment_replay_identifier=self._get_judgment_replay_identifier(),
                    prepended_text=prepended_text,
                    category=self._scale.category,
                )
            ),
        )

        return [self._convert_score(unvalidated_score)]

    def _judgment_replay_identifier(self) -> dict[str, object]:
        """Return the shared scale conversion contract."""
        return {"version": 1}

    def _score_judgment_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Replay retained numeric-scale judgment evidence.

        Returns:
            list[Score]: The normalized replay score.
        """
        unvalidated = _parse_judgment_observation(
            observation=observation,
            evidence=evidence,
            response_handler=self._response_handler,
            scorer_identifier=self.get_identifier(),
            judgment_replay_identifier=self._get_judgment_replay_identifier(),
            expectation=expectation,
            category=self._scale.category,
        )
        return [self._convert_score(unvalidated)]

    def _convert_score(self, unvalidated: UnvalidatedScore) -> Score:
        return unvalidated.to_score(
            score_value=str(
                self.scale_value_float(
                    float(unvalidated.raw_score_value),
                    self._scale.minimum_value,
                    self._scale.maximum_value,
                )
            ),
            score_type="float_scale",
        )
