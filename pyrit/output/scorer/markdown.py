# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Markdown scorer information and evaluation metrics printers."""

import asyncio
import html
import re
from typing import Any

from pyrit.common.text_helper import escape_control_characters
from pyrit.models import ComponentIdentifier
from pyrit.models._json_report_types import ScorerNode
from pyrit.output.scorer.base import ScorerPrinterBase
from pyrit.output.scorer.json import JsonScorerPrinter
from pyrit.output.sink import Sink

_MD_SPECIAL_RE = re.compile(r"([\\`*_\[\]()#!|])")


def _md_cell(value: object) -> str:
    """
    Escape terminal controls, HTML entities, Markdown syntax, and line breaks for table cells.

    Returns:
        str: The escaped table cell text.
    """
    text = str(value) if value is not None else "—"
    normalized = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    safe_controls = escape_control_characters(normalized)
    safe_md = _MD_SPECIAL_RE.sub(r"\\\1", safe_controls)
    return html.escape(safe_md, quote=True)


class _BridgedJsonScorerPrinter(JsonScorerPrinter):
    """Delegate metric lookups back to the enclosing ``MarkdownScorerPrinter``."""

    def __init__(self, *, owner: "MarkdownScorerPrinter") -> None:
        super().__init__()
        self._owner = owner

    def _get_objective_metrics(self, *, scorer_identifier: ComponentIdentifier) -> Any:
        return self._owner._get_objective_metrics(scorer_identifier=scorer_identifier)

    def _get_harm_metrics(self, *, scorer_identifier: ComponentIdentifier, harm_category: str) -> Any:
        return self._owner._get_harm_metrics(scorer_identifier=scorer_identifier, harm_category=harm_category)


class MarkdownScorerPrinter(ScorerPrinterBase):
    """
    Markdown printer for scorer configuration and evaluation metrics.

    Reuses ``JsonScorerPrinter.build`` for behavioral identity projection and
    metric serialization without duplicating derivation logic.
    """

    def __init__(self, *, sink: Sink | None = None) -> None:
        """
        Initialize the Markdown scorer printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
        """
        super().__init__(sink=sink)
        self._json_printer = _BridgedJsonScorerPrinter(owner=self)

    async def render_async(self, *, scorer_identifier: ComponentIdentifier, harm_category: str | None = None) -> str:
        """
        Render scorer configuration and evaluation metrics as Markdown.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str | None): The harm category. None for objective scorers.

        Returns:
            str: The rendered Markdown document.
        """
        payload = await asyncio.to_thread(
            self._json_printer.build,
            scorer_identifier=scorer_identifier,
            harm_category=harm_category,
        )
        lines: list[str] = [f"# Scorer: {_md_cell(payload['class_name'])}", ""]

        if harm_category is not None:
            lines.extend([f"- **Harm Category:** {_md_cell(harm_category)}", ""])

        params = payload.get("params")
        if params:
            lines.extend(["## Parameters", "", "| Parameter | Value |", "| :--- | :--- |"])
            lines.extend(f"| {_md_cell(key)} | {_md_cell(val)} |" for key, val in params.items())
            lines.append("")

        children = payload.get("children")
        if children:
            lines.extend(["## Children", ""])
            self._append_children(lines=lines, children=children, depth=0)
            lines.append("")

        metrics = payload.get("metrics")
        lines.extend(["## Evaluation Metrics", ""])
        if metrics:
            lines.extend(["| Metric | Value |", "| :--- | :--- |"])
            lines.extend(f"| {_md_cell(key)} | {_md_cell(val)} |" for key, val in metrics.items())
        else:
            lines.append("_No evaluation metrics available._")
        lines.append("")
        return "\n".join(lines)

    def _append_children(
        self,
        *,
        lines: list[str],
        children: dict[str, ScorerNode | list[ScorerNode]],
        depth: int,
    ) -> None:
        indent = "  " * depth
        for child_name, child_value in children.items():
            nodes = child_value if isinstance(child_value, list) else [child_value]
            for node in nodes:
                lines.append(f"{indent}- **{_md_cell(child_name)}:** {_md_cell(node['class_name'])}")
                if node.get("params"):
                    param_summary = ", ".join(f"{_md_cell(k)}={_md_cell(v)}" for k, v in node["params"].items())
                    lines.append(f"{indent}  - params: {param_summary}")
                if node.get("children"):
                    self._append_children(lines=lines, children=node["children"], depth=depth + 1)


class MarkdownScorerMemoryPrinter(MarkdownScorerPrinter):
    """Markdown scorer printer that fetches evaluation metrics from the registry."""

    def _get_objective_metrics(self, *, scorer_identifier: ComponentIdentifier) -> Any:
        """
        Fetch objective scorer evaluation metrics from the registry.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.

        Returns:
            Any: The metrics dataclass, or None if not found.
        """
        from pyrit.models import ScorerEvaluationIdentifier
        from pyrit.score import find_objective_metrics_by_eval_hash

        eval_hash = ScorerEvaluationIdentifier(scorer_identifier).eval_hash
        return find_objective_metrics_by_eval_hash(eval_hash=eval_hash)

    def _get_harm_metrics(self, *, scorer_identifier: ComponentIdentifier, harm_category: str) -> Any:
        """
        Fetch harm scorer evaluation metrics from the registry.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str): The harm's HarmCategory or HarmCategoryPillar name.

        Returns:
            Any: The metrics dataclass, or None if not found.
        """
        from pyrit.models import ScorerEvaluationIdentifier
        from pyrit.score.scorer_evaluation.scorer_metrics_io import find_harm_metrics_by_eval_hash

        eval_hash = ScorerEvaluationIdentifier(scorer_identifier).eval_hash
        return find_harm_metrics_by_eval_hash(eval_hash=eval_hash, harm_category=harm_category)
