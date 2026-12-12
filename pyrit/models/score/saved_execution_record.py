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
    The evidence of one ``Observation``, saved as a JSON file to score later without acquiring the evidence again.

    A record lets a scorer judge evidence captured earlier or outside PyRIT, with no execution backend or other
    acquisition, so a scorer can be built and tested on fixed evidence. Nothing in PyRIT writes records yet:
    write the JSON directly, or build a ``SavedExecutionRecord`` and call ``model_dump_json()``. Evidence that
    PyRIT already stored needs no record; judge it again with the scorer's ``score_observation_async``.

    ``payload`` accepts any ``ObservationPayload`` kind, selected by its ``kind`` field, such as program
    execution results or a file surface snapshot. ``SavedRecordObservationSource`` reads one record file
    and returns a new ``Observation``; pass that source to any scorer that takes an ``ObservationSource``
    for the record's scorable type. The format follows PyRIT's payload types and changes when they change.

    A record holds the observation's ``scorable``, ``acquisition``, ``observed_at`` and ``payload`` under
    a ``schema_version``; ``acquisition`` says whether the payload's evidence is complete. A record has no
    ``id`` or ``source_identifier``: the reading source supplies both, so each read yields a new
    observation. A record also has no ``metadata``, so the rebuilt observation has none. Every field is
    required, so a record that omits one is rejected instead of being completed with a default. The
    payload and scorable keep their own validators, and the ``Observation`` built from a record checks
    that its acquisition agrees with its payload.

    Conversation and scorer target response payloads hold message piece IDs and digests instead of
    message content, so a record of either depends on the memory database that stores those messages.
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
