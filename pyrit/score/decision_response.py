# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Read the JSON that ``LiteLLMDecisionTarget`` returns, for the scorers that consume it."""

from __future__ import annotations

import json
from typing import Any

from pyrit.exceptions import InvalidJsonException


def parse_decision_response(text: str) -> dict[str, Any]:
    """
    Parse a decision response and check that it has an answers object.

    Args:
        text (str): The decision response JSON.

    Returns:
        dict[str, Any]: The response payload, whose ``answers`` value is an object.

    Raises:
        InvalidJsonException: If the text is not JSON or has no answers object.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidJsonException(message="The decision response is not valid JSON.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("answers"), dict):
        raise InvalidJsonException(message="The decision response must contain an answers object.")
    return payload


def read_decision_answer(payload: dict[str, Any], *, question_name: str) -> dict[str, Any] | None:
    """
    Read one question's answer from a parsed decision response.

    LiteLLM leaves a question out of ``answers`` when the model refuses it or does not answer it.

    Args:
        payload (dict[str, Any]): A payload from ``parse_decision_response``.
        question_name (str): The question whose answer is read.

    Returns:
        dict[str, Any] | None: The answer object, or None when the response has no answer for the question.

    Raises:
        InvalidJsonException: If the question's answer is not an object.
    """
    answers = payload["answers"]
    if question_name not in answers:
        return None
    answer = answers[question_name]
    if not isinstance(answer, dict):
        raise InvalidJsonException(
            message=f"The decision response has no answer object for question {question_name!r}."
        )
    return answer


def read_decision_probability(value: object) -> float | None:
    """
    Read a reported probability.

    The range check runs before any float conversion, so very large integers do not overflow.

    Args:
        value (object): The reported value.

    Returns:
        float | None: The value as a float when it is a number between 0 and 1, else None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        return None
    return float(value)
