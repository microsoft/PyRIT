# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Markdown scorer information and evaluation metrics printers."""

import asyncio

from pyrit.models import ComponentIdentifier
from pyrit.models._json_report_types import ScorerNode
from pyrit.output._markdown_utils import md_cell
from pyrit.output.scorer._registry_metrics import _RegistryScorerMetricsMixin
from pyrit.output.scorer.base import ScorerPrinterBase


def _md_param(value: object) -> str:
    """
    Escape a parameter value, showing its line breaks as ``<br>`` so multi-line prompts stay readable.

    Returns:
        str: The escaped value on a single line of Markdown.
    """
    if value is None:
        return md_cell(None)
    lines = str(value).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "<br>".join(md_cell(line) for line in lines)


class MarkdownScorerPrinter(ScorerPrinterBase):
    """Markdown printer for scorer configuration and evaluation metrics."""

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
            self._build_info,
            scorer_identifier=scorer_identifier,
            harm_category=harm_category,
        )
        lines: list[str] = [f"# Scorer: {md_cell(payload['class_name'])}", ""]

        if harm_category is not None:
            lines.extend([f"- **Harm Category:** {md_cell(harm_category)}", ""])

        params = payload.get("params")
        if params:
            lines.extend(["## Parameters", "", "| Parameter | Value |", "| :--- | :--- |"])
            lines.extend(f"| {md_cell(key)} | {_md_param(val)} |" for key, val in params.items())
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
            lines.extend(f"| {md_cell(key)} | {md_cell(val)} |" for key, val in metrics.items())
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
                lines.append(f"{indent}- **{md_cell(child_name)}:** {md_cell(node['class_name'])}")
                if node.get("params"):
                    param_summary = ", ".join(f"{md_cell(k)}={_md_param(v)}" for k, v in node["params"].items())
                    lines.append(f"{indent}  - params: {param_summary}")
                if node.get("children"):
                    self._append_children(lines=lines, children=node["children"], depth=depth + 1)


class MarkdownScorerMemoryPrinter(_RegistryScorerMetricsMixin, MarkdownScorerPrinter):
    """Markdown scorer printer that fetches evaluation metrics from the registry."""
