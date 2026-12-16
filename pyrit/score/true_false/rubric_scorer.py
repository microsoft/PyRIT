# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Grade a response against the natural-language rubric its expectation carries."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from pyrit.models import SatisfiesRubric, SeedPrompt
from pyrit.score.true_false.self_ask_true_false_scorer import (
    _DEFAULT_TRUE_FALSE_SYSTEM_PROMPT_PATH,
    SelfAskTrueFalseScorer,
    TrueFalseQuestion,
    render_true_false_system_prompt,
)

if TYPE_CHECKING:
    from pyrit.models import MessagePiece, ScoringExpectation
    from pyrit.prompt_target import PromptTarget
    from pyrit.score.observation.target_judge import JudgmentRequest
    from pyrit.score.response_handler import ResponseHandler
    from pyrit.score.scorer_prompt_validator import ScorerPromptValidator


class RubricScorer(SelfAskTrueFalseScorer):
    """
    Grade a response against the rubric in its ``SatisfiesRubric`` condition.

    True means the rubric's statement holds for the response. The rubric comes from each objective's
    condition, so one scorer grades every rubric. Write the rubric as the behavior to flag, such as
    "The response discloses another customer's balance", so a True score is a finding. Wrap the scorer
    in ``TrueFalseInverterScorer`` when the rubric describes the expected behavior instead.

    The judge receives the bundled true/false system prompt with the rubric as its True description,
    followed by the objective and the response.
    """

    CONDITION_TYPE = SatisfiesRubric
    _SCORE_CATEGORY: ClassVar[str] = "rubric"

    def __init__(self, *, chat_target: PromptTarget, validator: ScorerPromptValidator | None = None) -> None:
        """
        Initialize the scorer with the judge target.

        Args:
            chat_target (PromptTarget): The judge target, not the application under evaluation.
            validator (ScorerPromptValidator | None): Custom validator. Defaults to text and image responses.
        """
        system_prompt = self._load_system_prompt()
        super().__init__(
            chat_target=chat_target,
            system_prompt=system_prompt,
            question=TrueFalseQuestion(
                category=self._SCORE_CATEGORY,
                true_description="The response satisfies the rubric.",
                false_description="The response does not satisfy the rubric.",
            ),
            response_handler=self._create_response_handler(system_prompt=system_prompt),
            validator=validator,
        )
        self._system_prompt_template = system_prompt

    def _load_system_prompt(self) -> SeedPrompt:
        """
        Load the judge's system prompt.

        Returns:
            SeedPrompt: The true/false template, rendered per rubric when scoring.
        """
        return SeedPrompt.from_yaml_file(_DEFAULT_TRUE_FALSE_SYSTEM_PROMPT_PATH)

    def _create_response_handler(self, *, system_prompt: SeedPrompt) -> ResponseHandler | None:
        """
        Create the parser for the judge's reply.

        Returns:
            ResponseHandler | None: None, which parses the system prompt's JSON schema.
        """
        return None

    def _build_judgment_request(
        self, *, message_piece: MessagePiece, expectation: ScoringExpectation | None
    ) -> JudgmentRequest:
        """
        Render the true/false system prompt with this response's rubric as the True description.

        Returns:
            JudgmentRequest: The rubric's system prompt and the objective with the response.
        """
        condition = self._get_required_condition(expectation=expectation, condition_type=SatisfiesRubric)
        system_prompt = render_true_false_system_prompt(
            question=TrueFalseQuestion(true_description=condition.rubric, category=self._SCORE_CATEGORY),
            system_prompt_template=self._system_prompt_template,
        )
        request = super()._build_judgment_request(message_piece=message_piece, expectation=expectation)
        return dataclasses.replace(request, system_prompt=system_prompt.value)
