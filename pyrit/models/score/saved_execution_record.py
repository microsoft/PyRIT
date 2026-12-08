# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The saved form of one observation's evidence, read back later to score it without acquiring it again."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, field_validator

from pyrit.models.score.observation import (  # noqa: TC001 (runtime-required by Pydantic)
    Acquisition,
    ObservationPayload,
)
from pyrit.models.score.scorable import ScorableUnion  # noqa: TC001 (runtime-required by Pydantic)


class SavedExecutionRecord(BaseModel):
    """
    The evidence of one ``Observation``, saved as a JSON file.

    The payload holds whatever that observation acquired about its scorable, which can be one
    program run, several, or none; ``acquisition`` says whether that evidence is complete. A record
    holds the ``scorable``, ``acquisition``, ``observed_at`` and ``payload`` of the observation
    under a ``schema_version``. It has no ``id`` or ``source_identifier``: the
    source that reads it supplies both, so each read yields a new observation. Every field is
    required, so a record that omits one is rejected instead of being completed with a default.
    The payload and scorable keep their own validators. The ``Observation`` built from a record
    checks that its acquisition agrees with its payload.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1]
    scorable: ScorableUnion
    acquisition: Acquisition
    observed_at: AwareDatetime
    payload: ObservationPayload

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: Any) -> Any:
        """
        Require the exact supported schema version, without numeric coercion.

        Returns:
            Any: The supported schema version.

        Raises:
            ValueError: If the version is not exactly the supported integer.
        """
        if type(value) is not int or value != 1:
            raise ValueError("Unsupported saved execution record schema_version; expected 1.")
        return value
