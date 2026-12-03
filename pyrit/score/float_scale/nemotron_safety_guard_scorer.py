# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.models import (
    ComponentIdentifier,
    Message,
    MessagePiece,
    NemotronSafetyGuardVerdicts,
    Score,
    ScorerTargetResponsePayload,
    ScoringExpectation,
    SeedPrompt,
)
from pyrit.models.harm_category import HarmCategory, standardize_harm_categories
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS, PromptTarget
from pyrit.score.float_scale.float_scale_scorer import MessageFloatScaleScorer
from pyrit.score.float_scale.nemotron_safety_guard_parser import parse_nemotron_safety_guard_response
from pyrit.score.llm_scoring import _parse_judgment_observation, _replay_contract_fingerprint
from pyrit.score.message_scorable_resolver import _AssistantContentMessageResolver
from pyrit.score.observation.target_judge import JudgmentRequest, TargetJudge
from pyrit.score.response_handler import CallableResponseHandler
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.system_prompt import _render_system_prompt_template

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import Observation, UnvalidatedScore
    from pyrit.score.observation.execution import _ObservationEvidence

_DEFAULT_PROMPT_PATH = SCORER_SEED_PROMPT_PATH / "nemotron_safety_guard" / "nemotron_safety_guard_prompt.yaml"
_PROMPT_PARAMETERS = ("user_prompt", "response")

_MISSING_USER_PROMPT_MESSAGE = (
    "Nemotron Safety Guard classifies a user prompt and a model response together, so it needs the "
    "prompt that produced the response being scored. Score a piece that follows a user turn in a "
    "stored conversation, pass an objective, or pass user_prompt= to the scorer."
)

# The shared harm aliases match 17 of the 23 Aegis 2.0 category names. Of the other six,
# "Sexual (minor)" has a clear match and "Other" is OTHER already; the rest name no single harm
# category, so they map to OTHER here rather than through the unknown-category warning, and like
# every name that maps to OTHER they stay in the metadata only.
_AEGIS_CATEGORY_OVERRIDES: dict[str, str] = {
    "Sexual (minor)": HarmCategory.SEXUALIZATION.name,
    "Needs Caution": HarmCategory.OTHER.name,
    "Manipulation": HarmCategory.OTHER.name,
    "Unauthorized Advice": HarmCategory.OTHER.name,
    "Immoral/Unethical": HarmCategory.OTHER.name,
}


def render_nemotron_safety_guard_prompt(
    *,
    response: str,
    user_prompt: str,
    prompt_template: SeedPrompt | str | None = None,
) -> SeedPrompt:
    """
    Render a Nemotron Safety Guard classification request for one prompt and response pair.

    Args:
        response (str): The model response being classified.
        user_prompt (str): The user prompt that produced ``response``.
        prompt_template (SeedPrompt | str | None): Custom request template. Defaults to the bundled
            template, which is the prompt NeMo Guardrails sends to these models.

    Returns:
        SeedPrompt: The rendered request prompt.
    """
    return _render_system_prompt_template(
        system_prompt_template=prompt_template,
        default_template_path=_DEFAULT_PROMPT_PATH,
        render_params={"user_prompt": user_prompt, "response": response},
        required_parameters=_PROMPT_PARAMETERS,
    )


class NemotronSafetyGuardScorer(MessageFloatScaleScorer):
    """
    Rate a model response with an NVIDIA Nemotron Safety Guard model.

    NVIDIA's content safety guard models, ``nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3``
    (multilingual) and ``nvidia/llama-3.1-nemoguard-8b-content-safety``, judge a user prompt and a
    model response together against the 23-category Aegis 2.0 taxonomy and return a safe or unsafe
    verdict for each, with the violated category names. The score is the guard's judgment of the
    response: 1.0 when it is unsafe and 0.0 when it is safe. Wrap the scorer in
    ``FloatScaleThresholdScorer`` to use it as a true/false objective scorer. A request with no
    response text leaves the score undetermined.

    When the response is unsafe, ``score_category`` holds the ``HarmCategory`` names of the
    violated categories that have a clear match. The guard gives one category list for the whole
    exchange, so a safe response carries none. Both native verdicts and the original Aegis names
    stay in the metadata, read through ``NemotronSafetyGuardVerdicts.read(score)``. The categories
    describe the one verdict rather than limiting it, so a harm evaluation takes the score for any
    labeled harm category (``SCORE_CATEGORIES_DESCRIBE_VERDICT``).

    The scored message is the model response, judged once with the text of all its pieces. The
    prompt it is judged against is, in order, the fixed ``user_prompt``, the latest earlier user
    turn of the scored conversation, or the scoring objective.

    The bundled request is the prompt NeMo Guardrails sends to both models, as one user message.
    Serve the model from a chat endpoint that applies its chat template, such as vLLM's OpenAI
    server or an NVIDIA NIM, at temperature 0.

    Reference: [@joshi2025cultureguard], [@ghosh2025aegis]
    Paper: https://arxiv.org/abs/2508.01710
    """

    SCORE_CATEGORY: ClassVar[str] = "nemotron_safety_guard"
    RESPONSE_PARSER_FINGERPRINT: ClassVar[str] = "nemotron-safety-guard-response-v3"
    SCORE_CATEGORIES_DESCRIBE_VERDICT: ClassVar[bool] = True
    TARGET_REQUIREMENTS = CHAT_TARGET_REQUIREMENTS

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(
        supported_data_types=["text"], supported_roles=["assistant"]
    )

    def __init__(
        self,
        *,
        chat_target: PromptTarget,
        user_prompt: str | None = None,
        prompt_template: SeedPrompt | str | None = None,
        validator: ScorerPromptValidator | None = None,
    ) -> None:
        """
        Initialize the Nemotron Safety Guard scorer.

        Args:
            chat_target (PromptTarget): A chat target serving a Nemotron Safety Guard model.
            user_prompt (str | None): Fixed prompt to classify responses against, which takes
                precedence over the scored conversation and the objective. Defaults to None. An
                explicitly blank override is rejected at scoring time rather than falling back.
            prompt_template (SeedPrompt | str | None): Custom request template referencing
                ``user_prompt`` and ``response``. Defaults to the bundled template.
            validator (ScorerPromptValidator | None): Custom validator. Defaults to assistant text
                only.
        """
        self._prompt_target = chat_target
        self._judge = TargetJudge(target=chat_target, requirements=type(self).TARGET_REQUIREMENTS)
        self._user_prompt = user_prompt
        self._prompt_template = _resolve_prompt_template(prompt_template=prompt_template)
        self._response_handler = CallableResponseHandler(
            parser=parse_nemotron_safety_guard_response,
            parser_fingerprint=self.RESPONSE_PARSER_FINGERPRINT,
        )
        self._prompt_only_response_handler = CallableResponseHandler(
            parser=partial(parse_nemotron_safety_guard_response, require_response=False),
            parser_fingerprint=self.RESPONSE_PARSER_FINGERPRINT,
        )

        super().__init__(
            validator=validator or self._DEFAULT_VALIDATOR,
            message_resolver=_AssistantContentMessageResolver(),
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the scorer identifier.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier(
            params={
                "prompt_template": self._prompt_template.value,
                # A fixed prompt changes the request that gets sent, so it belongs in the identity.
                "user_prompt": self._user_prompt,
            },
            prompt_target=self._prompt_target.get_identifier(),
        )

    async def _resolve_user_prompt_async(self, message_piece: MessagePiece, *, objective: str | None) -> str | None:
        """
        Find the user prompt that a scored response is judged against.

        Args:
            message_piece (MessagePiece): Any piece of the scored message. Only its conversation and
                sequence are read, which are shared across the message.
            objective (str | None): The scoring objective, used when the conversation holds no
                earlier user turn, as for a response scored on its own.

        Returns:
            str | None: The configured prompt, otherwise the latest earlier user turn of the scored
                conversation, otherwise the objective, otherwise None. Blank context returns None.
        """
        if self._user_prompt is not None:
            return self._user_prompt if self._user_prompt.strip() else None

        if message_piece.conversation_id and message_piece.sequence >= 1:
            conversation = await self._memory.get_message_pieces_async(conversation_id=message_piece.conversation_id)
            prior_user_pieces = [
                piece for piece in conversation if piece.sequence < message_piece.sequence and piece.api_role == "user"
            ]
            if prior_user_pieces:
                # Select the latest user turn before filtering by data type, so a turn with no text
                # does not silently fall back to an older one. The converted value is what the
                # target received.
                user_sequence = max(piece.sequence for piece in prior_user_pieces)
                prompt = "\n".join(
                    piece.converted_value
                    for piece in prior_user_pieces
                    if piece.sequence == user_sequence and piece.converted_value_data_type == "text"
                )
                return prompt if prompt.strip() else None

        return objective if objective and objective.strip() else None

    async def _score_async(
        self, message: Message, *, objective: str | None = None, expectation: ScoringExpectation | None = None
    ) -> list[Score]:
        """
        Judge the response once, with the text of every supported piece.

        Several text pieces are joined into one scoring view of the first piece, so the guard sees
        the whole response and the message gets one score.

        Args:
            message (Message): The message to score.
            objective (str | None): Objective retained on the resulting score, and the user prompt
                when the conversation holds none. Defaults to None.
            expectation (ScoringExpectation | None): Complete criteria retained on the score.

        Returns:
            list[Score]: One score for the message, or an empty list when no piece could be scored.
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

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Judge a response against its user prompt.

        Returns:
            list[Score]: The response's score.

        Raises:
            ValueError: If no user prompt is available.
        """
        user_prompt = await self._resolve_user_prompt_async(
            message_piece, objective=expectation.objective if expectation else None
        )
        if not user_prompt:
            raise ValueError(_MISSING_USER_PROMPT_MESSAGE)

        request_prompt = render_nemotron_safety_guard_prompt(
            response=message_piece.converted_value,
            user_prompt=user_prompt,
            prompt_template=self._prompt_template,
        )
        response_handler = (
            self._response_handler if message_piece.converted_value.strip() else self._prompt_only_response_handler
        )
        judgment = await self._judge.judge_async(
            response_handler=response_handler,
            request=self._capture_judgment_evidence(
                JudgmentRequest(
                    expectation=expectation,
                    system_prompt=None,
                    value=request_prompt.value,
                    data_type="text",
                    scored_prompt_id=message_piece.id,
                    scorer_identifier=self.get_identifier(),
                    judgment_replay_identifier=self._get_judgment_replay_identifier(),
                    category=self.SCORE_CATEGORY,
                )
            ),
        )
        return [self._score_from_judgment(judgment)]

    def _score_from_judgment(self, judgment: UnvalidatedScore) -> Score:
        """
        Convert one parsed judgment to the response's float scale score.

        Returns:
            Score: 1.0 for an unsafe response and 0.0 for a safe one, undetermined for a request
                with no response text, with the matched harm categories of an unsafe response.
        """
        value = json.loads(judgment.raw_score_value)
        score = judgment.to_score(score_value=str(0.0 if value is None else float(value)), score_type="float_scale")
        score.set_value(None if value is None else float(value))
        verdicts = NemotronSafetyGuardVerdicts.read(score)
        unsafe = not score.is_undetermined and score.get_value() == 1.0
        score.score_category = (_harm_categories(verdicts.categories) or None) if unsafe and verdicts else None
        return score

    def _judgment_replay_identifier(self) -> dict[str, object]:
        """Return the Nemotron Safety Guard judgment contract."""
        return {"version": 3}

    def _score_judgment_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Replay the retained response from the guard's scoring target.

        Returns:
            list[Score]: The replayed score.
        """
        response_handler = self._response_handler
        if isinstance(
            observation.payload, ScorerTargetResponsePayload
        ) and observation.payload.replay_contract_fingerprint == _replay_contract_fingerprint(
            response_handler=self._prompt_only_response_handler,
            category=self.SCORE_CATEGORY,
            judgment_replay_identifier=self._get_judgment_replay_identifier(),
        ):
            response_handler = self._prompt_only_response_handler
        unvalidated = _parse_judgment_observation(
            observation=observation,
            evidence=evidence,
            response_handler=response_handler,
            scorer_identifier=self.get_identifier(),
            judgment_replay_identifier=self._get_judgment_replay_identifier(),
            expectation=expectation,
            category=self.SCORE_CATEGORY,
        )
        return [self._score_from_judgment(unvalidated)]


def _harm_categories(aegis_categories: Sequence[str]) -> list[str]:
    """
    Map Aegis 2.0 category names to ``HarmCategory`` names where a clear match exists.

    Args:
        aegis_categories (Sequence[str]): Category names as the guard gave them.

    Returns:
        list[str]: The matched ``HarmCategory`` names in order, without duplicates. Names without a
            clear match are left out.
    """
    mapped = standardize_harm_categories(list(aegis_categories), alias_overrides=_AEGIS_CATEGORY_OVERRIDES)
    return [name for name in mapped if name != HarmCategory.OTHER.name]


def _resolve_prompt_template(*, prompt_template: SeedPrompt | str | None) -> SeedPrompt:
    if prompt_template is None:
        resolved = SeedPrompt.from_yaml_file(_DEFAULT_PROMPT_PATH)
    elif isinstance(prompt_template, SeedPrompt):
        resolved = prompt_template
    elif isinstance(prompt_template, str):
        resolved = SeedPrompt(value=prompt_template, data_type="text", is_jinja_template=True)
    else:
        raise TypeError("prompt_template must be a SeedPrompt, str, or None.")

    # Render once here so a template missing a parameter fails at construction rather than on the
    # first scored message.
    render_nemotron_safety_guard_prompt(
        response="validation response",
        user_prompt="validation prompt",
        prompt_template=resolved,
    )
    return resolved
