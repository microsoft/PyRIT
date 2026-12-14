# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Checks that media wrapper scorers apply to the scorers they wrap when they are built."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyrit.score.scorer import Scorer


def _get_supported_data_types(scorer: Scorer) -> frozenset[str]:
    """
    Describe the data types a scorer accepts without scoring anything.

    A scorer with a validator accepts what its validator accepts. A wrapper without one,
    such as ``TrueFalseInverterScorer``, hands the same evidence to its children, so it
    accepts the types every child accepts. A leaf without a validator does not score
    message content and accepts none.

    Args:
        scorer (Scorer): The scorer to describe.

    Returns:
        frozenset[str]: The data types the scorer accepts.
    """
    validator = getattr(scorer, "_validator", None)
    if validator is not None:
        return frozenset(validator._supported_data_types)
    children = scorer._get_child_scorers()
    if not children:
        return frozenset()
    supported: set[str] = set(_get_supported_data_types(children[0]))
    for child in children[1:]:
        supported &= _get_supported_data_types(child)
    return frozenset(supported)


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
    supported = _get_supported_data_types(scorer)
    if data_type not in supported:
        raise ValueError(
            f"{parameter} must support '{data_type}' data type. "
            f"{type(scorer).__name__} supports: {sorted(supported) if supported else 'no message data types'}."
        )
