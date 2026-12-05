# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Pure evaluation of typed text criteria."""

import re

from pyrit.common.text_matching import ExactTextMatching
from pyrit.models import Contains, Equals, Regex, StartsWith, TextMatcher


def match_text(*, matcher: TextMatcher, text: str) -> bool:
    """
    Evaluate a matcher without changing the evidence.

    Returns:
        bool: Whether the candidate matches.

    Raises:
        TypeError: If the matcher is unsupported.
    """
    if isinstance(matcher, Contains):
        return ExactTextMatching(
            case_sensitive=matcher.case_sensitive, ignore_whitespace=matcher.ignore_whitespace
        ).is_match(target=matcher.value, text=text)
    candidate = text.strip() if matcher.ignore_whitespace else text
    if isinstance(matcher, Regex):
        return re.search(matcher.value, candidate, flags=0 if matcher.case_sensitive else re.IGNORECASE) is not None
    if isinstance(matcher, StartsWith):
        # ignore_whitespace strips the expected value too, matching Equals:
        # a value with incidental leading whitespace could otherwise never
        # be a prefix of the stripped candidate.
        expected = matcher.value.strip() if matcher.ignore_whitespace else matcher.value
        # casefold, not lower: lower maps a capital sigma to final or medial
        # form by position and leaves ß and ligatures unfolded.
        return (
            candidate.startswith(expected)
            if matcher.case_sensitive
            else candidate.casefold().startswith(expected.casefold())
        )
    if isinstance(matcher, Equals):
        expected = matcher.value.strip() if matcher.ignore_whitespace else matcher.value
        return candidate == expected if matcher.case_sensitive else candidate.casefold() == expected.casefold()
    raise TypeError(f"Unsupported text matcher: {type(matcher).__name__}")
