# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Import saved observation evidence without executing the recorded program."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import aiofiles

from pyrit.common.utils import to_sha256
from pyrit.models import (
    ComponentIdentifier,
    Observation,
    ObservationOrigin,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
)
from pyrit.score.observation.program_text_resolver import _ProgramTextResolver

if TYPE_CHECKING:
    from pyrit.converter import Converter
    from pyrit.models import Scorable


class SavedObservationSource:
    """
    Import saved evidence as a new ``Observation`` without calling an execution backend.

    The file holds ``scorable``, ``acquisition``, ``observed_at``, ``payload`` and optional
    ``metadata``. Each read supplies a new ``id`` and this source's ``source_identifier``;
    neither may appear at the top level. ``export_json`` preserves the original identity in
    metadata for reference only. The scorable must match the caller's exactly. To replay
    an observation already in memory, pass it to the scorer's ``score_observation_async`` instead.

    Program results come from the file. To verify ``program_sha256``, the source reads loose
    text directly or resolves stored content or a single message piece through ``CentralMemory``.
    The reference must match even if another reference resolves to identical text. A matching
    digest checks the program text, not the authenticity of the results. A run without results
    may omit the digest, in which case the source does not need the program text.

    The source identifier includes the resolved file path. Use a distinct path for each record
    if you reuse scores, since replacing the contents of a file does not change its identifier.
    """

    def __init__(self, *, record_path: str | Path, message_program_converter: Converter | None = None) -> None:
        """
        Initialize with the record file to read.

        Args:
            record_path (str | Path): The JSON file holding one observation's evidence.
            message_program_converter (Converter | None): The same deterministic text converter
                used to select the original program from a stored message. Defaults to using
                the message text verbatim. Does not apply to loose or stored content.

        Raises:
            ValueError: If the converter does not accept and produce text.
        """
        self._record_path = Path(record_path).resolve()
        self._program_resolver = _ProgramTextResolver(message_program_converter=message_program_converter)

    def get_identifier(self) -> ComponentIdentifier:
        """
        Identify the source by its resolved file path and optional message converter.

        Returns:
            ComponentIdentifier: The nonsecret source configuration.
        """
        return ComponentIdentifier.of(
            self,
            params={"record_path": str(self._record_path)},
            children={"message_program_converter": self._program_resolver.converter_identifier},
        )

    async def acquire_async(self, *, scorable: Scorable) -> Observation:
        """
        Read the record and return its evidence about the caller's scorable.

        Args:
            scorable (Scorable): The scorable the record must have been saved for.

        Returns:
            Observation: The saved evidence, with a new ID and this source's identifier.

        Raises:
            ValueError: If the file is invalid, the scorable differs, or the program cannot
                be resolved or does not match the recorded digest.
            OSError: If the file cannot be read.
        """
        observation = await self._read_observation_async()
        if observation.scorable != scorable:
            raise ValueError(f"Observation {self._record_path} was saved for a different scorable.")
        payload = observation.payload
        if (
            isinstance(scorable, ProgramExecutionScorable)
            and isinstance(payload, ProgramExecutionObservationPayload)
            and payload.program_sha256 is not None
        ):
            program = await self._program_resolver.resolve_async(scorable=scorable)
            if to_sha256(program) != payload.program_sha256:
                raise ValueError(
                    f"Saved observation {self._record_path} holds results for a different program: "
                    "its program_sha256 is not the digest of the program text."
                )
        return observation

    async def _read_observation_async(self) -> Observation:
        """
        Read and validate the record file.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If the file is not a valid record.
        """
        try:
            async with aiofiles.open(self._record_path, encoding="utf-8") as record_file:
                data = json.loads(await record_file.read())
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            if "id" in data or "source_identifier" in data:
                raise ValueError("Omit id and source_identifier; the source supplies both.")
            if "observed_at" not in data:
                raise ValueError("Include observed_at with the original observation time.")
            data["source_identifier"] = self.get_identifier()
            observation = Observation.model_validate(data)
            ObservationOrigin.from_metadata(metadata=observation.metadata)
            return observation
        except ValueError as error:
            raise ValueError(f"Saved observation {self._record_path} is not valid: {error}") from error

    @staticmethod
    def export_json(*, observation: Observation) -> str:
        """
        Serialize evidence for import, keeping the first reported origin in metadata.

        Args:
            observation (Observation): The evidence to export.

        Returns:
            str: JSON without a top-level ID or source identifier, which the reader supplies.

        Raises:
            ValueError: If the existing origin metadata is malformed.
        """
        if ObservationOrigin.from_metadata(metadata=observation.metadata) is None:
            origin = ObservationOrigin(
                original_id=observation.id, original_source_identifier=observation.source_identifier
            )
            observation = observation.model_copy(update={"metadata": observation.metadata | origin.to_metadata()})
        return observation.model_dump_json(exclude={"id", "source_identifier"})
