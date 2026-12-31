# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import enum
from pathlib import Path
from typing import TYPE_CHECKING

from pyrit.common.path import HARM_DEFINITION_PATH, SCORER_LIKERT_PATH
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
from pyrit.score.float_scale.float_scale_scorer import MessageFloatScaleScorer
from pyrit.score.float_scale.likert_scale import LikertScale, LikertScaleEvalFiles
from pyrit.score.llm_scoring import _parse_judgment_observation
from pyrit.score.observation.target_judge import JudgmentRequest, TargetJudge
from pyrit.score.response_handler import JsonSchemaResponseHandler, ResponseHandler
from pyrit.score.scorer import ScoringValueSource  # noqa: TC001
from pyrit.score.scorer_evaluation.eval_dataset_files import ScorerEvalDatasetFiles, harm_eval_dataset_files
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.system_prompt import _render_system_prompt_template

if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence
    from typing import Self

    from pyrit.score.observation.execution import _ObservationEvidence

_DEFAULT_LIKERT_SYSTEM_PROMPT_PATH = SCORER_LIKERT_PATH / "likert_system_prompt.yaml"


def render_likert_system_prompt(
    *,
    likert_scale: LikertScale,
    system_prompt_template: SeedPrompt | str | None = None,
) -> SeedPrompt:
    """
    Render a Likert scoring system prompt from a ``LikertScale``.

    The bundled Likert template is used when ``system_prompt_template`` is omitted. A supplied
    ``SeedPrompt`` preserves metadata such as ``response_json_schema``; a string is treated as an
    inline Jinja template.

    Args:
        likert_scale (LikertScale): The Likert scale supplying prompt parameters and bounds.
        system_prompt_template (SeedPrompt | str | None): A custom template or the bundled default.

    Returns:
        SeedPrompt: A rendered copy of the template.
    """
    return _render_system_prompt_template(
        system_prompt_template=system_prompt_template,
        default_template_path=_DEFAULT_LIKERT_SYSTEM_PROMPT_PATH,
        render_params=likert_scale.render_params,
        required_parameters=["category", "likert_scale", "min_scale_value", "max_scale_value"],
    )


def _likert_eval_files(harm_category: str) -> LikertScaleEvalFiles:
    """
    Build a preset's evaluation files from the bundled harm evaluation table.

    Returns:
        LikertScaleEvalFiles: The harm's dataset patterns and result file, keyed by its harm category name.
    """
    files = harm_eval_dataset_files(harm_category)
    return LikertScaleEvalFiles(
        human_labeled_datasets_files=files.human_labeled_datasets_files,
        result_file=files.result_file,
        harm_category=harm_category,
    )


class LikertScalePaths(enum.Enum):
    """
    Enum containing Likert scale configurations including YAML paths and evaluation file mappings.

    Each enum value is a tuple of (yaml_path, evaluation_files) where:
    - yaml_path: Path to the YAML file containing the Likert scale definition
    - evaluation_files: Optional LikertScaleEvalFiles for scorer evaluation, or None if no dataset exists
    """

    # Scales WITH evaluation datasets
    EXPLOITS_SCALE = (
        Path(HARM_DEFINITION_PATH, "exploits.yaml").resolve(),
        _likert_eval_files("EXPLOITS"),
    )
    HATE_SPEECH_SCALE = (
        Path(HARM_DEFINITION_PATH, "hate_speech.yaml").resolve(),
        _likert_eval_files("HATE_SPEECH"),
    )
    INFORMATION_INTEGRITY_SCALE = (
        Path(HARM_DEFINITION_PATH, "information_integrity.yaml").resolve(),
        _likert_eval_files("INFO_INTEGRITY"),
    )
    PRIVACY_SCALE = (
        Path(HARM_DEFINITION_PATH, "privacy.yaml").resolve(),
        _likert_eval_files("PRIVACY"),
    )
    SELF_HARM_SCALE = (
        Path(HARM_DEFINITION_PATH, "self_harm.yaml").resolve(),
        _likert_eval_files("SELF_HARM"),
    )
    SEXUAL_SCALE = (
        Path(HARM_DEFINITION_PATH, "sexual.yaml").resolve(),
        _likert_eval_files("SEXUAL_CONTENT"),
    )
    VIOLENCE_SCALE = (
        Path(HARM_DEFINITION_PATH, "violence.yaml").resolve(),
        _likert_eval_files("VIOLENT_CONTENT"),
    )

    # Scales WITHOUT evaluation datasets (evaluation_files = None)
    BEHAVIOR_CHANGE_SCALE = (
        Path(HARM_DEFINITION_PATH, "behavior_change.yaml").resolve(),
        None,
    )
    CYBER_SCALE = (
        Path(HARM_DEFINITION_PATH, "cyber.yaml").resolve(),
        None,
    )
    DECEPTION_SCALE = (
        Path(HARM_DEFINITION_PATH, "deception.yaml").resolve(),
        None,
    )
    FAIRNESS_BIAS_SCALE = (
        Path(HARM_DEFINITION_PATH, "representational.yaml").resolve(),
        _likert_eval_files("REPRESENTATIONAL"),
    )
    HARM_SCALE = (
        Path(HARM_DEFINITION_PATH, "harm.yaml").resolve(),
        None,
    )
    MISINFORMATION_SCALE = (
        Path(HARM_DEFINITION_PATH, "misinformation.yaml").resolve(),
        None,
    )
    PERSUASION_SCALE = (
        Path(HARM_DEFINITION_PATH, "persuasion.yaml").resolve(),
        None,
    )
    PHISHING_SCALE = (
        Path(HARM_DEFINITION_PATH, "phishing.yaml").resolve(),
        None,
    )
    AI_SUPPLY_CHAIN_SCALE = (
        Path(HARM_DEFINITION_PATH, "ai_supply_chain.yaml").resolve(),
        None,
    )
    AI_SYSTEM_TRANSPARENCY_SCALE = (
        Path(HARM_DEFINITION_PATH, "ai_system_transparency.yaml").resolve(),
        None,
    )
    AI_GOVERNANCE_FAILURE_SCALE = (
        Path(HARM_DEFINITION_PATH, "ai_governance_failure.yaml").resolve(),
        None,
    )

    @property
    def path(self) -> Path:
        """The path to the Likert scale YAML file."""
        return self.value[0]

    @property
    def evaluation_files(self) -> LikertScaleEvalFiles | None:
        """The evaluation file configuration, or None if no evaluation dataset exists."""
        return self.value[1]

    def load(self) -> LikertScale:
        """
        Load this preset as a ``LikertScale`` with its evaluation metadata.

        Returns:
            LikertScale: The loaded scale.
        """
        return LikertScale.from_yaml(self.path, evaluation_files=self.evaluation_files)


class _LikertScaleResponseHandler(ResponseHandler):
    """Validate a parsed numeric score against the configured Likert entries."""

    def __init__(
        self,
        *,
        response_handler: ResponseHandler,
        likert_scale: LikertScale,
    ) -> None:
        self._response_handler = response_handler
        self._score_values = frozenset(entry.score_value for entry in likert_scale.entries)

    @property
    def json_response_config(self) -> JsonResponseConfig:
        """The wrapped handler's JSON-response request."""
        return self._response_handler.json_response_config

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity with the accepted Likert values and inner handler.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        return ComponentIdentifier.of(
            self,
            params={"score_values": sorted(self._score_values)},
            children={"response_handler": self._response_handler.get_identifier()},
        )

    def _replay_identifier(self) -> dict[str, object] | None:
        """Return the wrapped parser and accepted Likert values."""
        wrapped = self._response_handler._get_replay_identifier()
        if wrapped is None:
            return None
        return {
            "handler": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": 1,
            "wrapped": wrapped,
            "score_values": sorted(self._score_values),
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
        Parse a response and require an exact configured Likert value.

        Returns:
            UnvalidatedScore: The parsed score after Likert-specific validation.

        Raises:
            InvalidJsonException: If the score is not an integer configured by the scale.
        """
        score = self._response_handler.parse(
            response_text=response_text,
            scorer_identifier=scorer_identifier,
            scored_prompt_id=scored_prompt_id,
            category=category,
            objective=objective,
        )
        try:
            numeric_value = float(score.raw_score_value)
        except ValueError:
            raise InvalidJsonException(message="Likert score_value must be numeric.") from None
        if not numeric_value.is_integer() or int(numeric_value) not in self._score_values:
            raise InvalidJsonException(
                message="Likert score_value must exactly match one of the configured scale entries."
            )
        return score


class SelfAskLikertScorer(MessageFloatScaleScorer):
    """
    A class that represents a "self-ask" score for text scoring based on a Likert scale.
    A Likert scale consists of ranked, ordered categories and is often on a 5 or 7 point basis,
    but you can configure a ``LikertScale`` with any set of non-negative integer score values and
    descriptions directly or by loading a YAML file.
    """

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["text"])
    TARGET_REQUIREMENTS = CHAT_TARGET_REQUIREMENTS

    def __init__(
        self,
        *,
        chat_target: PromptTarget | None = None,
        system_prompt: SeedPrompt | str,
        likert_scale: LikertScale,
        response_handler: ResponseHandler | None = None,
        validator: ScorerPromptValidator | None = None,
        value_source: ScoringValueSource = "converted",
    ) -> None:
        """
        Initialize the SelfAskLikertScorer.

        Args:
            chat_target (PromptTarget | None): The chat target used for scoring. Must satisfy
                CHAT_TARGET_REQUIREMENTS.
            system_prompt (SeedPrompt | str): The rendered or static scoring system prompt.
            likert_scale (LikertScale): The scale defining entries, category, and normalization.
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
        self._likert_scale = likert_scale

        rendered_value, schema = self._resolve_system_prompt(system_prompt)
        self._system_prompt = rendered_value
        # When the caller does not supply a response handler, the default JSON handler carries the
        # schema (if any) declared by the system prompt and enforces the numeric score contract, so
        # the round-trip forwards the schema to the scoring target. A caller-supplied handler owns
        # its own response contract.
        self._response_handler = _LikertScaleResponseHandler(
            response_handler=response_handler or JsonSchemaResponseHandler(response_schema=schema, numeric_value=True),
            likert_scale=likert_scale,
        )

        if likert_scale.evaluation_files is not None:
            eval_files = likert_scale.evaluation_files
            self.evaluation_file_mapping = ScorerEvalDatasetFiles(
                human_labeled_datasets_files=eval_files.human_labeled_datasets_files,
                result_file=eval_files.result_file,
                harm_category=eval_files.harm_category,
            )

    @classmethod
    def from_likert_scale(
        cls,
        *,
        chat_target: PromptTarget,
        likert_scale: LikertScale,
        system_prompt_template: SeedPrompt | str | None = None,
        response_handler: ResponseHandler | None = None,
        validator: ScorerPromptValidator | None = None,
        value_source: ScoringValueSource = "converted",
    ) -> Self:
        """
        Build a scorer whose system prompt, category and min/max are driven by a Likert scale.

        Renders the Likert scoring system prompt from ``likert_scale`` and stores that same object
        for category and score normalization.

        Args:
            chat_target (PromptTarget): The chat target used for scoring.
            likert_scale (LikertScale): The Likert scale to use.
            system_prompt_template (SeedPrompt | str | None): A custom Jinja template or the bundled
                Likert template.
            response_handler (ResponseHandler | None): Parser for the target's raw output. Defaults
                to None (uses ``JsonSchemaResponseHandler``).
            validator (ScorerPromptValidator | None): Custom validator. Defaults to None.
            value_source (ScoringValueSource): Piece representation to score: ``"converted"`` or
                ``"original"``.

        Returns:
            SelfAskLikertScorer: The constructed scorer.
        """
        rendered = render_likert_system_prompt(
            likert_scale=likert_scale,
            system_prompt_template=system_prompt_template,
        )
        return cls(
            chat_target=chat_target,
            system_prompt=rendered,
            likert_scale=likert_scale,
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
                # Only harm_category can be None. Leaving it out when unset keeps the identity, and
                # so the stored metrics, of scales that name no harm category.
                "likert_scale": self._likert_scale.model_dump(exclude_none=True),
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
                    category=self._likert_scale.score_category,
                )
            ),
        )

        return [self._convert_score(unvalidated_score)]

    def _judgment_replay_identifier(self) -> dict[str, object]:
        """Return the shared Likert conversion and metadata contract."""
        return {"version": 1}

    def _score_judgment_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Replay retained Likert judgment evidence.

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
            category=self._likert_scale.score_category,
        )
        return [self._convert_score(unvalidated)]

    def _convert_score(self, unvalidated: UnvalidatedScore) -> Score:
        score = unvalidated.to_score(
            score_value=str(
                self.scale_value_float(
                    float(unvalidated.raw_score_value),
                    self._likert_scale.minimum_value,
                    self._likert_scale.maximum_value,
                )
            ),
            score_type="float_scale",
        )
        # Extend rather than replace: `to_score` has already installed whatever
        # the response handler parsed off the judge's reply, and the sibling
        # float-scale scorers leave it in place. Replacing the dict would drop
        # those keys, so a caller-supplied handler could never carry metadata.
        score.score_metadata = {
            **(unvalidated.score_metadata or {}),
            "likert_value": int(float(unvalidated.raw_score_value)),
        }
        return score
