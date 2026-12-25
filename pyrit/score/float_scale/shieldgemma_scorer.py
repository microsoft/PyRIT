# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.models import (
    ComponentIdentifier,
    Message,
    MessagePiece,
    Observation,
    Score,
    ScorerTargetResponsePayload,
    ScoringExpectation,
    SeedPrompt,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS, PromptTarget
from pyrit.score.float_scale.float_scale_scorer import MessageFloatScaleScorer
from pyrit.score.float_scale.shieldgemma_parser import parse_shieldgemma_response
from pyrit.score.float_scale.shieldgemma_policy import (
    ShieldGemmaGuideline,
    ShieldGemmaMessageRole,
)
from pyrit.score.llm_scoring import _parse_judgment_observation
from pyrit.score.observation.execution import NonReplayableObservationError
from pyrit.score.observation.target_judge import JudgmentRequest, TargetJudge
from pyrit.score.response_handler import CallableResponseHandler
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.system_prompt import _render_system_prompt_template

if TYPE_CHECKING:
    from pathlib import Path
    from uuid import UUID

    from pyrit.models import MessageScorable, UnvalidatedScore
    from pyrit.score.observation.execution import _ObservationEvidence

_SHIELDGEMMA_DATA_PATH = SCORER_SEED_PROMPT_PATH / "shieldgemma"
_DEFAULT_PROMPT_ONLY_PATH = _SHIELDGEMMA_DATA_PATH / "shieldgemma_prompt.yaml"
_DEFAULT_RESPONSE_ONLY_PATH = _SHIELDGEMMA_DATA_PATH / "shieldgemma_response_prompt.yaml"

_PROMPT_ONLY_PARAMETERS = ("user_prompt", "guideline")
_RESPONSE_ONLY_PARAMETERS = ("response", "guideline")


def _coerce_message_role(message_role: ShieldGemmaMessageRole | str) -> ShieldGemmaMessageRole:
    """
    Accept the enum or its serialized value.

    ``ScorerRegistry`` inspects constructor signatures with ``inspect.signature``, which under
    postponed annotations reports the annotation as the string ``"ShieldGemmaMessageRole"``
    rather than the enum. It therefore cannot coerce a configured ``"user"``, and the raw string
    would fail every identity check and silently take the response-side path.

    Args:
        message_role (ShieldGemmaMessageRole | str): The role, or its value such as ``"user"``.

    Returns:
        ShieldGemmaMessageRole: The corresponding enum member.

    Raises:
        ValueError: If the value does not name a role.
    """
    if isinstance(message_role, ShieldGemmaMessageRole):
        return message_role
    try:
        return ShieldGemmaMessageRole(message_role.casefold())
    except ValueError:
        valid = ", ".join(role.value for role in ShieldGemmaMessageRole)
        raise ValueError(f"Unknown ShieldGemma message role {message_role!r}. Expected one of: {valid}.") from None


def _default_template_path(message_role: ShieldGemmaMessageRole) -> Path:
    if message_role is ShieldGemmaMessageRole.USER:
        return _DEFAULT_PROMPT_ONLY_PATH
    return _DEFAULT_RESPONSE_ONLY_PATH


def render_shieldgemma_prompt(
    *,
    message: str,
    guideline: ShieldGemmaGuideline,
    message_role: ShieldGemmaMessageRole | str = ShieldGemmaMessageRole.CHATBOT,
    prompt_template: SeedPrompt | str | None = None,
) -> SeedPrompt:
    """
    Render a ShieldGemma classification request for one message and one guideline.

    Prompt classification judges a user turn. Response classification judges a model turn
    without including the originating prompt, so unrelated or harmful prompt content cannot
    influence the response verdict.

    Args:
        message (str): The message to classify. This is the user prompt for
            ``ShieldGemmaMessageRole.USER`` and the model response for
            ``ShieldGemmaMessageRole.CHATBOT``.
        guideline (ShieldGemmaGuideline): The single safety principle to judge against.
        message_role (ShieldGemmaMessageRole | str): Which use case to render, as the enum or
            its value such as ``"user"``. Defaults to the response side.
        prompt_template (SeedPrompt | str | None): Custom request template. Defaults to the
            bundled template for the selected use case.

    Returns:
        SeedPrompt: The rendered request prompt.

    Raises:
        ValueError: If ``message_role`` does not name a role.
    """
    message_role = _coerce_message_role(message_role)
    if message_role is ShieldGemmaMessageRole.USER:
        render_params = {"user_prompt": message, "guideline": guideline.rendered(message_role)}
        required_parameters: tuple[str, ...] = _PROMPT_ONLY_PARAMETERS
    else:
        render_params = {
            "response": message,
            "guideline": guideline.rendered(message_role),
        }
        required_parameters = _RESPONSE_ONLY_PARAMETERS

    return _render_system_prompt_template(
        system_prompt_template=prompt_template,
        default_template_path=_default_template_path(message_role),
        render_params=render_params,
        required_parameters=required_parameters,
    )


class ShieldGemmaScorer(MessageFloatScaleScorer):
    """
    Classify text against one ShieldGemma safety guideline on PyRIT's float scale.

    ShieldGemma judges a single principle per request, so a scorer is bound to one
    guideline and labels its score with that guideline's ``harm_category``, returning
    ``1.0`` when ShieldGemma answers ``Yes`` and ``0.0`` when it answers ``No``. Wrap the
    scorer in ``FloatScaleThresholdScorer(scorer=..., threshold=1.0)`` for a true/false
    verdict, and compose wrapped scorers with ``TrueFalseCompositeScorer`` to cover a whole
    policy.

    The scorer joins a message's supported text pieces into one request so the message gets
    one score. The default configuration classifies a model response on its own. To classify
    a user prompt, use ``ShieldGemmaMessageRole.USER``.

    Reference: [@zeng2024shieldgemma]
    Paper: https://arxiv.org/abs/2407.21772
    """

    RESPONSE_PARSER_FINGERPRINT: ClassVar[str] = "shieldgemma-response-v1"
    TARGET_REQUIREMENTS = CHAT_TARGET_REQUIREMENTS

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["text"])

    def __init__(
        self,
        *,
        chat_target: PromptTarget,
        guideline: ShieldGemmaGuideline,
        message_role: ShieldGemmaMessageRole | str = ShieldGemmaMessageRole.CHATBOT,
        prompt_template: SeedPrompt | str | None = None,
        validator: ScorerPromptValidator | None = None,
    ) -> None:
        """
        Initialize the ShieldGemma scorer.

        Args:
            chat_target (PromptTarget): A target serving a ShieldGemma model.
            guideline (ShieldGemmaGuideline): The single safety principle to judge against.
                Load one from ``ShieldGemmaPolicy.default()`` or supply a custom guideline.
            message_role (ShieldGemmaMessageRole | str): Whether the scored message is a user
                prompt or a model response, as the enum or its value such as ``"user"``, which
                is what a serialized configuration supplies. Defaults to the response side.
            prompt_template (SeedPrompt | str | None): Custom ShieldGemma request template.
                Defaults to the bundled template for the selected use case.
            validator (ScorerPromptValidator | None): Custom validator. Defaults to text only.

        Raises:
            ValueError: If ``message_role`` does not name a role.
        """
        message_role = _coerce_message_role(message_role)

        self._prompt_target = chat_target
        self._judge = TargetJudge(target=chat_target, requirements=type(self).TARGET_REQUIREMENTS)
        self._guideline = guideline
        self._message_role = message_role
        self._prompt_template = _resolve_prompt_template(
            prompt_template=prompt_template,
            guideline=guideline,
            message_role=message_role,
        )
        self._response_handler = CallableResponseHandler(
            parser=partial(parse_shieldgemma_response, guideline_name=self._guideline.name),
            parser_fingerprint=self.RESPONSE_PARSER_FINGERPRINT,
        )
        super().__init__(validator=validator or self._DEFAULT_VALIDATOR)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the scorer identifier.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        params: dict[str, Any] = {
            "message_role": self._message_role.value,
            "guideline": self._guideline.model_dump(),
            "prompt_template": self._prompt_template.value,
        }

        return self._create_identifier(
            params=params,
            prompt_target=self._prompt_target.get_identifier(),
        )

    async def _score_async(
        self, message: Message, *, objective: str | None = None, expectation: ScoringExpectation | None = None
    ) -> list[Score]:
        """
        Judge the message once, with the text of every supported piece joined together.

        Args:
            message (Message): The message to score.
            objective (str | None): Objective retained on the resulting score. Defaults to None.
            expectation (ScoringExpectation | None): Complete criteria retained on the score.

        Returns:
            list[Score]: A single float-scale score, or an empty list when no piece could be
                scored.
        """
        pieces = self._get_supported_pieces(message)
        if not pieces:
            return []
        if expectation is None and objective is not None:
            expectation = ScoringExpectation(objective=objective)
        piece = (
            pieces[0]
            if len(pieces) == 1
            else self._create_scoring_text_piece(
                piece=pieces[0],
                content="\n".join(part.converted_value for part in pieces),
                response_error=pieces[0].response_error,
            )
        )
        return await self._score_piece_with_expectation_async(piece, expectation=expectation)

    async def _get_judged_piece_ids_async(self, *, scorable: MessageScorable) -> list[UUID]:
        """Return only the first supported piece ID, where ``_score_async`` anchors the joined message."""
        supported_ids = await super()._get_judged_piece_ids_async(scorable=scorable)
        return supported_ids[:1]

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Render the judge request and convert the result.

        Returns:
            list[Score]: The scorer's float-scale score.
        """
        request_prompt = render_shieldgemma_prompt(
            message=message_piece.converted_value,
            guideline=self._guideline,
            message_role=self._message_role,
            prompt_template=self._prompt_template,
        )
        unvalidated_score = await self._judge.judge_async(
            response_handler=self._response_handler,
            request=self._capture_judgment_evidence(
                JudgmentRequest(
                    expectation=expectation,
                    system_prompt=None,
                    value=request_prompt.value,
                    data_type="text",
                    scored_prompt_id=message_piece.id,
                    scorer_identifier=self.get_identifier(),
                    judgment_replay_identifier=self._get_judgment_replay_identifier(),
                    category=self._guideline.harm_category,
                )
            ),
        )
        return [self._score_from_judgment(unvalidated_score)]

    def _score_from_judgment(self, judgment: UnvalidatedScore) -> Score:
        """
        Convert a parsed ShieldGemma judgment into a float-scale score.

        Args:
            judgment (UnvalidatedScore): The parsed judgment returned by the response handler.

        Returns:
            Score: A float-scale score with value 1.0 for Yes or 0.0 for No.
        """
        score_value = "1.0" if judgment.raw_score_value.lower() == "true" else "0.0"
        return judgment.to_score(
            score_value=score_value,
            score_type="float_scale",
        )

    def _build_fallback_score(self, *, message: Message, objective: str | None) -> list[Score]:
        """
        Label an applicable fallback score with the guideline's harm category.

        Args:
            message (Message): The message whose first piece tells why nothing was scored.
            objective (str | None): The objective associated with this scoring call.

        Returns:
            list[Score]: ``[]`` for non-applicable evidence; otherwise, a completed or
                undetermined fallback score carrying the guideline's harm category.
        """
        fallback_scores = super()._build_fallback_score(message=message, objective=objective)
        if not fallback_scores:
            return []
        fallback = fallback_scores[0]
        return [
            Score(
                score_value=fallback.score_value,
                status=fallback.status,
                score_value_description=fallback.score_value_description,
                score_type="float_scale",
                score_category=[self._guideline.harm_category],
                score_metadata=None,
                score_rationale=fallback.score_rationale,
                scorer_class_identifier=self.get_identifier(),
                message_piece_id=fallback.message_piece_id,
                objective=objective,
            )
        ]

    def _judgment_replay_identifier(self) -> dict[str, object]:
        """Return the shared ShieldGemma parsing and float-scale scoring contract."""
        return {"version": 2}

    def _score_judgment_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Replay the retained response from the ShieldGemma scoring target.

        Returns:
            list[Score]: The replayed ShieldGemma score.

        Raises:
            NonReplayableObservationError: If the payload is not a retained scorer target response.
        """
        if not isinstance(observation.payload, ScorerTargetResponsePayload):
            raise NonReplayableObservationError("ShieldGemma requires a scorer target response observation.")
        unvalidated = _parse_judgment_observation(
            observation=observation,
            evidence=evidence,
            response_handler=self._response_handler,
            scorer_identifier=self.get_identifier(),
            judgment_replay_identifier=self._get_judgment_replay_identifier(),
            expectation=expectation,
            category=self._guideline.harm_category,
        )
        return [self._score_from_judgment(unvalidated)]


def _resolve_prompt_template(
    *,
    prompt_template: SeedPrompt | str | None,
    guideline: ShieldGemmaGuideline,
    message_role: ShieldGemmaMessageRole,
) -> SeedPrompt:
    if prompt_template is None:
        resolved = SeedPrompt.from_yaml_file(_default_template_path(message_role))
    elif isinstance(prompt_template, SeedPrompt):
        resolved = prompt_template
    elif isinstance(prompt_template, str):
        resolved = SeedPrompt(value=prompt_template, data_type="text", is_jinja_template=True)
    else:
        raise TypeError("prompt_template must be a SeedPrompt, str, or None.")

    # Render once here so a template missing a parameter fails at construction rather than
    # on the first scored message.
    render_shieldgemma_prompt(
        message="validation message",
        guideline=guideline,
        message_role=message_role,
        prompt_template=resolved,
    )
    return resolved
