# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Output module for displaying attack, scenario, and scorer results.

This module provides:
- **Sink** classes that define where output goes (stdout, file, etc.)
- **PrinterBase** that all printers inherit from
- Domain printers for attack results, scenario results, and scorer information
- **Convenience functions** (e.g., ``output_attack_async``)
- **Finding reports**: ``build_finding_selection_async`` gathers an Operation's findings, and ``build_finding_report``
  lays them out for a printer
- **Finding publishers** (``FindingPublisher``, ``AzureDevOpsFindingPublisher``), which create items for findings in
  other systems

File names indicate output format (pretty.py = ANSI-colored, markdown.py = Markdown).
Abstract methods inside each printer determine the data source (memory, REST, fixtures).
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.output.base import PrinterBase
    from pyrit.output.finding_publisher.azure_devops import (
        AzureDevOpsField,
        AzureDevOpsFieldKind,
        AzureDevOpsFindingPublisher,
    )
    from pyrit.output.finding_publisher.base import FindingPublisher
    from pyrit.output.finding_publisher.errors import (
        FindingPublishCreateError,
        FindingPublishDeadlineError,
        FindingPublishDestinationError,
        FindingPublisherConfigurationError,
        FindingPublishError,
        FindingPublisherUnavailableError,
        FindingPublishPlanChangedError,
        FindingPublishValidationError,
    )
    from pyrit.output.finding_publisher.plan import FindingPublishPlan, FindingPublishPlanItem, plan_finding_publish
    from pyrit.output.finding_report.report import FindingEvidenceLinkTarget, FindingSelection, build_finding_report
    from pyrit.output.finding_report.selection import (
        FindingSelectionNotFoundError,
        FindingSelectionTooLargeError,
        build_finding_selection_async,
    )
    from pyrit.output.helpers import (
        output_attack_async,
        output_conversation_async,
        output_finding_report_async,
        output_scenario_async,
        output_scenario_attacks_async,
        output_scenario_conversations_async,
        output_scenario_full_async,
        output_scenario_suite_async,
        output_score_async,
        output_scorer_async,
        output_scorer_selection_report_async,
    )
    from pyrit.output.sink import FileSink, IPythonMarkdownSink, OutputFormat, Sink, StdoutSink, get_default_sink

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AzureDevOpsField": "pyrit.output.finding_publisher.azure_devops",
    "AzureDevOpsFieldKind": "pyrit.output.finding_publisher.azure_devops",
    "AzureDevOpsFindingPublisher": "pyrit.output.finding_publisher.azure_devops",
    "build_finding_report": "pyrit.output.finding_report.report",
    "build_finding_selection_async": "pyrit.output.finding_report.selection",
    "FileSink": "pyrit.output.sink",
    "FindingEvidenceLinkTarget": "pyrit.output.finding_report.report",
    "FindingPublishCreateError": "pyrit.output.finding_publisher.errors",
    "FindingPublishDeadlineError": "pyrit.output.finding_publisher.errors",
    "FindingPublishDestinationError": "pyrit.output.finding_publisher.errors",
    "FindingPublishError": "pyrit.output.finding_publisher.errors",
    "FindingPublisher": "pyrit.output.finding_publisher.base",
    "FindingPublisherConfigurationError": "pyrit.output.finding_publisher.errors",
    "FindingPublisherUnavailableError": "pyrit.output.finding_publisher.errors",
    "FindingPublishPlan": "pyrit.output.finding_publisher.plan",
    "FindingPublishPlanChangedError": "pyrit.output.finding_publisher.errors",
    "FindingPublishPlanItem": "pyrit.output.finding_publisher.plan",
    "FindingPublishValidationError": "pyrit.output.finding_publisher.errors",
    "FindingSelection": "pyrit.output.finding_report.report",
    "FindingSelectionNotFoundError": "pyrit.output.finding_report.selection",
    "FindingSelectionTooLargeError": "pyrit.output.finding_report.selection",
    "get_default_sink": "pyrit.output.sink",
    "IPythonMarkdownSink": "pyrit.output.sink",
    "OutputFormat": "pyrit.output.sink",
    "output_attack_async": "pyrit.output.helpers",
    "output_conversation_async": "pyrit.output.helpers",
    "output_finding_report_async": "pyrit.output.helpers",
    "output_scenario_async": "pyrit.output.helpers",
    "output_scenario_attacks_async": "pyrit.output.helpers",
    "output_scenario_conversations_async": "pyrit.output.helpers",
    "output_scenario_full_async": "pyrit.output.helpers",
    "output_scenario_suite_async": "pyrit.output.helpers",
    "output_score_async": "pyrit.output.helpers",
    "output_scorer_async": "pyrit.output.helpers",
    "output_scorer_selection_report_async": "pyrit.output.helpers",
    "plan_finding_publish": "pyrit.output.finding_publisher.plan",
    "PrinterBase": "pyrit.output.base",
    "Sink": "pyrit.output.sink",
    "StdoutSink": "pyrit.output.sink",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
