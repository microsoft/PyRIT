# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Checks that media wrapper scorers apply to the scorers they wrap when they are built."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.score.message_scorer import MessageScorer

if TYPE_CHECKING:
    from pyrit.score.scorer import Scorer


def _validate_wrapped_scorer(
    scorer: object,
    *,
    parameter: str,
    expected_type: type[Scorer],
    data_type: str,
) -> None:
    """
    Reject a wrapped scorer of the wrong kind or one that cannot read the wrapper's media.

    Args:
        scorer (object): The scorer passed to the wrapper.
        parameter (str): The wrapper's parameter name, used in the error message.
        expected_type (type[Scorer]): The scorer kind the wrapper aggregates, such as
            ``TrueFalseScorer`` or ``FloatScaleScorer``.
        data_type (str): The data type the wrapper hands to the scorer.

    Raises:
        ValueError: If the scorer is not an ``expected_type`` or does not support ``data_type``.
    """
    if not isinstance(scorer, expected_type):
        raise ValueError(f"{parameter} must be a {expected_type.__name__}, got {type(scorer).__name__}.")
    if data_type not in scorer._get_supported_data_types():
        raise ValueError(
            f"{parameter} must support '{data_type}' data type. "
            f"{_describe_data_type_support(scorer, data_type=data_type)}"
        )


def _describe_data_type_support(scorer: Scorer, *, data_type: str) -> str:
    """
    Say what a scorer reads, naming the wrapped scorers that keep a wrapper from reading ``data_type``.

    Returns:
        str: For a wrapper that reads what its scorers read, the wrapped scorers at any depth that
            do not support ``data_type``; otherwise the scorer's own data types.
    """
    unsupported = _find_unsupported_scorers(scorer, data_type=data_type)
    if unsupported == [scorer]:
        return f"{type(scorer).__name__} supports: {_format_data_types(scorer._get_supported_data_types())}."
    details = "; ".join(
        f"{type(found).__name__} supports {_format_data_types(found._get_supported_data_types())}"
        for found in unsupported
    )
    return f"{type(scorer).__name__} wraps scorers that do not support it: {details}."


def _find_unsupported_scorers(scorer: Scorer, *, data_type: str) -> list[Scorer]:
    """
    Find the scorers whose own declarations keep ``scorer`` from reading ``data_type``.

    A message scorer or a leaf answers for itself. A wrapper that reads what its scorers read
    is limited by each wrapped scorer that cannot read ``data_type``.

    Returns:
        list[Scorer]: ``scorer`` itself, or the wrapped scorers that do not support ``data_type``.
    """
    children = scorer._get_child_scorers()
    if not children or isinstance(scorer, MessageScorer):
        return [scorer]
    return [
        found
        for child in children
        if data_type not in child._get_supported_data_types()
        for found in _find_unsupported_scorers(child, data_type=data_type)
    ]


def _format_data_types(data_types: frozenset[str]) -> str:
    """
    Format data types for an error message.

    Returns:
        str: The sorted data types, or a note that there are none.
    """
    return str(sorted(data_types)) if data_types else "no message data types"
