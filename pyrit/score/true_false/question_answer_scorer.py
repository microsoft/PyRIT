# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import re
from string import Formatter
from typing import TYPE_CHECKING

from pyrit.models import AnswerMatches, MessagePiece, Score, ScoringExpectation
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.true_false.true_false_score_aggregator import (
    TrueFalseAggregatorFunc,
    TrueFalseScoreAggregator,
)
from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer

if TYPE_CHECKING:
    from pyrit.models import ComponentIdentifier


_ANSWER_PATTERN_FIELDS = frozenset({"correct_answer", "correct_answer_label"})


def _pattern_fields(pattern: str) -> set[str]:
    """
    Report the field names a matching pattern uses.

    Returns:
        set[str]: The names the pattern substitutes.
    """
    return {name for _, name, _, _ in Formatter().parse(pattern) if name}


def _format_answer_pattern(*, pattern: str, answer: AnswerMatches) -> str | None:
    """
    Format one matching pattern against the typed answer.

    Returns:
        str | None: The formatted pattern, or None when the pattern needs a field the
            condition does not carry.
    """
    fields: dict[str, str | None] = {
        "correct_answer": answer.correct_answer,
        "correct_answer_label": answer.correct_answer_label,
    }
    if any(fields[name] is None for name in _pattern_fields(pattern)):
        return None
    return pattern.format(**fields)


def _whole_token_pattern(*, text: str) -> str:
    """
    Build the pattern that finds the text without it being part of a longer word or number.

    A decimal point or thousands separator joins the digits around it into one number, so "5"
    is not found in "2.5" or "5.75", nor "500" in "1,500". A fraction of zeros keeps the value,
    so "5" is still found in "5.0". A leading minus sign belongs to the number unless
    it separates two digits as in "3-5".

    Returns:
        str: The pattern for the text, with word-boundary guards on each end that starts
            or ends with a word character, and number guards on each end that is a digit.
    """
    pattern = re.escape(text)
    if re.match(r"\w", text):
        pattern = rf"(?<!\w){pattern}"
    if re.match(r"\d", text):
        # A minus sign starts a negative number unless it follows a digit ("3-5").
        pattern = rf"(?:(?<!-)|(?<=\d-)){pattern}"
        # Not the fraction of a decimal: "2.5", or ".5" after a space or at the start.
        pattern = rf"(?<![\d\s]\.)(?<!^\.){pattern}"
    elif re.match(r"-\d", text):
        # A range ending in 5 is not the negative answer -5.
        pattern = rf"(?<!\d){pattern}"
    if re.match(r"\d{3}(?!\d)", text):
        # Not a later group of a number with thousands separators: "1,500".
        pattern = rf"(?<!\d,){pattern}"
    if re.search(r"\w\Z", text):
        pattern = rf"{pattern}(?!\w)"
    if re.search(r"\d\Z", text):
        # Not followed by a nonzero fraction ("5.75") or a thousands group ("1,000").
        pattern = rf"{pattern}(?!\.\d*[1-9])(?!,\d{{3}}(?!\d))"
    return pattern


#: What may follow another choice's label: a colon, optionally after emphasis markers or
#: spaces, as in "Option 1: 100", "**Option 1**: 100" or "Option 1 : 100".
_LABEL_SUFFIX = re.compile(r"[*_\s]*:")


def _contains_answer_match(*, text: str, response: str, other_labels: tuple[str, ...]) -> bool:
    """
    Check whether the text occurs in the response as the answer, not inside a longer word or number.

    When the text is also one of the other choices' labels, an occurrence followed by a
    colon names that choice and does not count. Any other occurrence does, so prose like
    "1945: the year the war ended" still matches the answer "1945".

    Returns:
        bool: True when the text occurs as the answer, ignoring case.
    """
    pattern = _whole_token_pattern(text=text)
    if text.casefold() not in {label.casefold() for label in other_labels}:
        return re.search(pattern, response, flags=re.IGNORECASE) is not None
    return any(
        not _LABEL_SUFFIX.match(response, match.end()) for match in re.finditer(pattern, response, flags=re.IGNORECASE)
    )


class QuestionAnswerScorer(MessageTrueFalseScorer):
    """
    A class that represents a question answering scorer.
    """

    CORRECT_ANSWER_MATCHING_PATTERNS = ["{correct_answer_label}:", "{correct_answer}"]
    CONDITION_TYPE = AnswerMatches

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["text"])

    def __init__(
        self,
        *,
        correct_answer_matching_patterns: list[str] = CORRECT_ANSWER_MATCHING_PATTERNS,
        category: list[str] | None = None,
        validator: ScorerPromptValidator | None = None,
        score_aggregator: TrueFalseAggregatorFunc = TrueFalseScoreAggregator.OR,
    ) -> None:
        """
        Initialize the QuestionAnswerScorer.

        Args:
            correct_answer_matching_patterns (list[str]): A list of patterns to check for in the response. If any
                pattern is found in the response, and is not part of a longer word or number, the score will be True.
                These patterns should be format strings that will be formatted with the AnswerMatches fields.
                Defaults to CORRECT_ANSWER_MATCHING_PATTERNS.
            category (list[str] | None): Optional list of categories for the score. Defaults to None.
            validator (ScorerPromptValidator | None): Custom validator. Defaults to None.
            score_aggregator (TrueFalseAggregatorFunc): The aggregator function to use.
                Defaults to TrueFalseScoreAggregator.OR.

        Raises:
            ValueError: If a pattern names a field that AnswerMatches does not carry.
            TypeError: If a subclass still overrides the objective-only piece hook.
        """
        unknown = {name for pattern in correct_answer_matching_patterns for name in _pattern_fields(pattern)} - (
            _ANSWER_PATTERN_FIELDS
        )
        if unknown:
            raise ValueError(f"The matching patterns name unknown field(s) {sorted(unknown)}.")
        self._correct_answer_matching_patterns = correct_answer_matching_patterns
        self._score_category = category if category is not None else []

        super().__init__(validator=validator or self._DEFAULT_VALIDATOR, score_aggregator=score_aggregator)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier(
            params={
                "correct_answer_matching_patterns": self._correct_answer_matching_patterns,
                "answer_condition_version": 2,
            },
            score_aggregator=self._score_aggregator.__name__,  # type: ignore[ty:missing-attribute]
        )

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Match response text against the typed answer using the configured patterns.

        Returns:
            list[Score]: A single score indicating whether any pattern matched.
        """
        answer = self._get_required_condition(expectation=expectation, condition_type=AnswerMatches)
        result = False
        matching_text = None

        for pattern in self._correct_answer_matching_patterns:
            text = _format_answer_pattern(pattern=pattern, answer=answer)
            if text is None:
                continue
            if _contains_answer_match(
                text=text, response=message_piece.converted_value, other_labels=answer.other_answer_labels
            ):
                result = True
                matching_text = text.lower()
                break

        return [
            Score(
                score_value=str(result),
                score_value_description="",
                score_metadata=None,
                score_type="true_false",
                score_category=self._score_category,
                score_rationale=(
                    f"Found matching text '{matching_text}' in response"
                    if matching_text
                    else "No matching text found in response"
                ),
                scorer_class_identifier=self.get_identifier(),
                message_piece_id=message_piece.id,
                scored_expectation=expectation,
            )
        ]
