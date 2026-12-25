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
    Build the pattern that finds the text without it being part of a longer word.

    Returns:
        str: The pattern for the text, with word-boundary guards on each end that starts
            or ends with a word character.
    """
    pattern = re.escape(text)
    if re.match(r"\w", text):
        pattern = rf"(?<!\w){pattern}"
    if re.search(r"\w\Z", text):
        pattern = rf"{pattern}(?!\w)"
    return pattern


def _digit_group_at(*, response: str, start: int) -> str:
    """Return the run of digits starting at ``start`` in the response."""
    end = start
    while end < len(response) and response[end].isdigit():
        end += 1
    return response[start:end]


def _is_part_of_longer_number(*, text: str, response: str, start: int, end: int) -> bool:
    """
    Check whether a numeric match is part of a longer number in the response.

    A decimal point or thousands separator between digits joins the match to the
    rest of the number, so ``5`` is not the answer in ``2.5`` or ``1,500``. A
    trailing all-zero fraction (``5.0``) keeps the integer value, and a comma
    that does not group three digits (``1,2,3``) is a list separator, so neither
    joins the match to a longer number. The checks use the numeric ends of the
    match, so signed answers (``-5``) and prefixed patterns (``Answer: 5``)
    are covered as well.

    Returns:
        bool: True when the match at ``start:end`` continues a longer number.
    """
    starts_numeric = text[:1].isdigit() or (len(text) > 1 and text[0] in "+-" and text[1].isdigit())
    ends_numeric = text[-1:].isdigit()
    if not (starts_numeric or ends_numeric):
        return False
    if starts_numeric:
        # Preceded by a decimal point: the match is a fraction (``2.5``, ``.5``, ``-.5``).
        if start >= 1 and response[start - 1] == ".":
            before = response[start - 2] if start >= 2 else ""
            if before == "" or before.isdigit() or before in "+-" or before.isspace():
                return True
        # Preceded by a thousands separator: the digit group starting at the match
        # is one three-digit group of the longer number.
        if (
            start >= 2
            and response[start - 1] == ","
            and response[start - 2].isdigit()
            and len(_digit_group_at(response=response, start=start)) == 3
        ):
            return True
    if ends_numeric:
        # Followed by a thousands separator and a three-digit group.
        if (
            end + 1 < len(response)
            and response[end] == ","
            and response[end + 1].isdigit()
            and len(_digit_group_at(response=response, start=end + 1)) == 3
        ):
            return True
        # Followed by a decimal point and a nonzero fraction.
        if end + 1 < len(response) and response[end] == "." and response[end + 1].isdigit():
            fraction_start = end + 1
            fraction = _digit_group_at(response=response, start=fraction_start)
            if any(digit != "0" for digit in fraction):
                return True
            # An all-zero fraction keeps the value only without a nonzero exponent (``5.0e1`` is 50).
            exponent_at = fraction_start + len(fraction)
            if exponent_at < len(response) and response[exponent_at] in "eE":
                exponent_start = exponent_at + 1
                if exponent_start < len(response) and response[exponent_start] in "+-":
                    exponent_start += 1
                exponent = _digit_group_at(response=response, start=exponent_start)
                return bool(exponent) and int(exponent) != 0
    return False


#: What may follow another choice's label: a colon, optionally after emphasis markers or
#: spaces, as in "Option 1: 100", "**Option 1**: 100" or "Option 1 : 100".
_LABEL_SUFFIX = re.compile(r"[*_\s]*:")


def _contains_answer_match(*, text: str, response: str, other_labels: tuple[str, ...]) -> bool:
    """
    Check whether the text occurs in the response as the answer, not as part of a longer word.

    When the text is also one of the other choices' labels, an occurrence followed by a
    colon names that choice and does not count. Any other occurrence does, so prose like
    "1945: the year the war ended" still matches the answer "1945".

    Returns:
        bool: True when the text occurs as the answer, ignoring case.
    """
    pattern = _whole_token_pattern(text=text)
    matches = [
        match
        for match in re.finditer(pattern, response, flags=re.IGNORECASE)
        if not _is_part_of_longer_number(text=text, response=response, start=match.start(), end=match.end())
    ]
    if text.casefold() not in {label.casefold() for label in other_labels}:
        return bool(matches)
    return any(not _LABEL_SUFFIX.match(response, match.end()) for match in matches)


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
                pattern is found in the response, and is not part of a longer word, the score will be True. These
                patterns should be format strings that will be formatted with the AnswerMatches fields. Defaults to
                CORRECT_ANSWER_MATCHING_PATTERNS.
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
