# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Structured JSON printer for scenario scorer selection reports."""

import json
from typing import Any

from pyrit.models import ScorerSelectionEntry, ScorerSelectionReport
from pyrit.output.base import PrinterBase
from pyrit.output.sink import Sink


class JsonScorerSelectionReportPrinter(PrinterBase):
    """
    JSON printer for a scenario's scorer selection report.

    Produces a structured payload containing each atomic group's selected scorer,
    requirements, and any rejected candidates with their rejection reasons.
    """

    def __init__(self, *, sink: Sink | None = None) -> None:
        """
        Initialize the JSON scorer selection report printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
        """
        super().__init__(sink=sink)

    def _serialize_entry(self, *, entry: ScorerSelectionEntry) -> dict[str, Any]:
        """
        Convert a single scorer selection entry into a JSON-serializable dictionary.

        Args:
            entry (ScorerSelectionEntry): The group's scorer selection entry.

        Returns:
            dict[str, Any]: Structured entry payload.
        """
        return {
            "atomic_attack_name": entry.atomic_attack_name,
            "display_group": entry.display_group,
            "group_kind": entry.group_kind.value,
            "technique": entry.technique,
            "required_capabilities": [capability.value for capability in entry.required_capabilities],
            "required_evaluation": entry.required_evaluation,
            "selected": entry.selected.model_dump(mode="json"),
            "rejected": [verdict.model_dump(mode="json") for verdict in entry.rejected],
        }

    def _build_payload(self, *, report: ScorerSelectionReport) -> dict[str, Any]:
        """
        Build the full JSON payload for a scorer selection report.

        Args:
            report (ScorerSelectionReport): The report to serialize.

        Returns:
            dict[str, Any]: The structured JSON report payload.
        """
        return {
            "view": "scorer_selection",
            "entry_count": len(report.entries),
            "entries": [self._serialize_entry(entry=entry) for entry in report.entries],
        }

    async def render_async(self, report: ScorerSelectionReport) -> str:
        """
        Render a scorer selection report as formatted JSON.

        Args:
            report (ScorerSelectionReport): The report to render.

        Returns:
            str: The JSON report string ending with a newline.
        """
        return json.dumps(self._build_payload(report=report), indent=2, ensure_ascii=True) + "\n"
