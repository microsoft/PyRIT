# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import dataclasses
import math
from abc import abstractmethod
from typing import Any

from pyrit.models import ComponentIdentifier, ScorerIdentifier, project_behavioral_identity
from pyrit.models._json_report_types import ScorerInfo, ScorerNode
from pyrit.output.base import PrinterBase
from pyrit.output.sink import Sink


class ScorerPrinterBase(PrinterBase):
    """
    Abstract base class for printing scorer information.

    Subclasses must implement _get_objective_metrics and _get_harm_metrics
    for data fetching, and write_async for rendering + writing.
    """

    def __init__(self, *, sink: Sink | None = None, metrics: Any | None = None) -> None:
        """Initialize the printer, optionally using already loaded metrics."""
        super().__init__(sink=sink)
        self._provided_metrics = metrics

    def _resolve_metrics(self, *, scorer_identifier: ComponentIdentifier, harm_category: str | None) -> Any:
        """
        Use supplied metrics without rehashing the identifier; otherwise query the registry.

        Returns:
            The supplied or registered metrics, or None if unavailable.
        """
        if self._provided_metrics is not None:
            return self._provided_metrics
        if harm_category is not None:
            return self._get_harm_metrics(scorer_identifier=scorer_identifier, harm_category=harm_category)
        return self._get_objective_metrics(scorer_identifier=scorer_identifier)

    @abstractmethod
    def _get_objective_metrics(self, *, scorer_identifier: ComponentIdentifier) -> Any:
        """
        Fetch objective scorer evaluation metrics.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.

        Returns:
            The metrics object, or None if not found.
        """

    @abstractmethod
    def _get_harm_metrics(self, *, scorer_identifier: ComponentIdentifier, harm_category: str) -> Any:
        """
        Fetch harm scorer evaluation metrics.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str): The harm's HarmCategory or HarmCategoryPillar name, e.g. "VIOLENT_CONTENT".

        Returns:
            The metrics object, or None if not found.
        """

    @abstractmethod
    async def render_async(self, *, scorer_identifier: ComponentIdentifier, harm_category: str | None = None) -> str:
        """
        Render scorer information and return it as a string.

        Auto-detects scorer type: if harm_category is provided, renders harm
        metrics; otherwise renders objective metrics.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str | None): The harm category. None for objective scorers.

        Returns:
            str: The rendered scorer information text.
        """

    def _build_info(self, *, scorer_identifier: ComponentIdentifier, harm_category: str | None = None) -> ScorerInfo:
        """
        Build the scorer's behavioral identity and evaluation metrics for a format class to render.

        Operational params are dropped from the identity; metrics are fetched using the original identifier.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str | None): The harm category. None for objective scorers.

        Returns:
            ScorerInfo: The scorer's class name, params, children, and metrics.
        """
        behavioral_identifier = project_behavioral_identity(scorer_identifier, identifier_type=ScorerIdentifier)
        info = self._build_scorer_info(behavioral_identifier)
        metrics = self._resolve_metrics(scorer_identifier=scorer_identifier, harm_category=harm_category)
        return {**info, "metrics": scorer_metrics_to_dict(metrics)}

    def _build_scorer_info(self, scorer_identifier: ComponentIdentifier) -> ScorerNode:
        """
        Build the class name / params / children block for a scorer, recursing into children.

        Args:
            scorer_identifier (ComponentIdentifier): The (behavioral) scorer identifier.

        Returns:
            ScorerNode: The scorer's ``class_name``, untruncated ``params`` (when any),
                and nested ``children`` (when any).
        """
        info: ScorerNode = {"class_name": scorer_identifier.class_name}
        if scorer_identifier.params:
            info["params"] = dict(scorer_identifier.params)
        children: dict[str, ScorerNode | list[ScorerNode]] = {}
        for child_name, child_value in scorer_identifier.children.items():
            if isinstance(child_value, list):
                children[child_name] = [self._build_scorer_info(child) for child in child_value]
            else:
                children[child_name] = self._build_scorer_info(child_value)
        if children:
            info["children"] = children
        return info


def scorer_metrics_to_dict(metrics: Any | None) -> dict[str, Any] | None:
    """
    Convert a scorer metrics dataclass to a JSON-safe dict.

    Drops ``trial_scores`` (a numpy array that is not JSON-serializable) and maps any
    non-finite float (``NaN`` / ``Infinity``, which some metrics report legitimately) to
    ``None``, since those tokens are not valid JSON and are rejected by strict parsers.

    Args:
        metrics (Any | None): The metrics dataclass, or None.

    Returns:
        dict[str, Any] | None: The serialized metrics, or None.
    """
    if metrics is None:
        return None
    data = {
        field.name: getattr(metrics, field.name)
        for field in dataclasses.fields(metrics)
        if field.name != "trial_scores" and not field.name.startswith("_")
    }
    # NaN / Infinity aren't valid JSON, so map non-finite floats to null for strict parsers.
    for key, value in data.items():
        if isinstance(value, float) and not math.isfinite(value):
            data[key] = None
    return data
