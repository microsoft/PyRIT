# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a failed attack does to the rest of a scenario run."""

from enum import StrEnum


class ScenarioErrorPolicy(StrEnum):
    """What a failed attack does to the rest of a scenario run."""

    #: Keep starting the other attacks, unless the failures look like a broken target.
    CONTINUE = "continue"

    #: Start no new attack once more objectives failed than ``max_retries`` allows.
    FAIL_FAST = "fail_fast"
