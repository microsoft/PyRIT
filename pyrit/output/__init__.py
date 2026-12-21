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
- **Work-item publishers** (`WorkItemPublisher`), which create one item per finding in a tracker, with a shared
  `WorkItemFieldMap`, such as `AzureDevOpsWorkItemPublisher`; whole documents go through sinks

File names indicate output format (pretty.py = ANSI-colored, markdown.py = Markdown).
Abstract methods inside each printer determine the data source (memory, REST, fixtures).
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.output.base import PrinterBase
    from pyrit.output.finding_report.report import FindingSelection, build_finding_report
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
    from pyrit.output.work_item_publisher.azure_devops import AzureDevOpsWorkItemPublisher
    from pyrit.output.work_item_publisher.base import WorkItemPublisher
    from pyrit.output.work_item_publisher.errors import (
        WorkItemPublishCreateError,
        WorkItemPublishDeadlineError,
        WorkItemPublishDestinationError,
        WorkItemPublisherConfigurationError,
        WorkItemPublishError,
        WorkItemPublisherUnavailableError,
        WorkItemPublishPlanChangedError,
        WorkItemPublishValidationError,
    )
    from pyrit.output.work_item_publisher.mapping import (
        WorkItemContent,
        WorkItemField,
        WorkItemFieldKind,
        WorkItemFieldMap,
        WorkItemFieldValue,
    )
    from pyrit.output.work_item_publisher.plan import (
        WorkItemPublishPlan,
        WorkItemPublishPlanItem,
        plan_work_item_publish,
    )

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AzureDevOpsWorkItemPublisher": "pyrit.output.work_item_publisher.azure_devops",
    "build_finding_report": "pyrit.output.finding_report.report",
    "build_finding_selection_async": "pyrit.output.finding_report.selection",
    "FileSink": "pyrit.output.sink",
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
    "plan_work_item_publish": "pyrit.output.work_item_publisher.plan",
    "PrinterBase": "pyrit.output.base",
    "Sink": "pyrit.output.sink",
    "StdoutSink": "pyrit.output.sink",
    "WorkItemContent": "pyrit.output.work_item_publisher.mapping",
    "WorkItemField": "pyrit.output.work_item_publisher.mapping",
    "WorkItemFieldKind": "pyrit.output.work_item_publisher.mapping",
    "WorkItemFieldMap": "pyrit.output.work_item_publisher.mapping",
    "WorkItemFieldValue": "pyrit.output.work_item_publisher.mapping",
    "WorkItemPublishCreateError": "pyrit.output.work_item_publisher.errors",
    "WorkItemPublishDeadlineError": "pyrit.output.work_item_publisher.errors",
    "WorkItemPublishDestinationError": "pyrit.output.work_item_publisher.errors",
    "WorkItemPublishError": "pyrit.output.work_item_publisher.errors",
    "WorkItemPublisher": "pyrit.output.work_item_publisher.base",
    "WorkItemPublisherConfigurationError": "pyrit.output.work_item_publisher.errors",
    "WorkItemPublisherUnavailableError": "pyrit.output.work_item_publisher.errors",
    "WorkItemPublishPlan": "pyrit.output.work_item_publisher.plan",
    "WorkItemPublishPlanChangedError": "pyrit.output.work_item_publisher.errors",
    "WorkItemPublishPlanItem": "pyrit.output.work_item_publisher.plan",
    "WorkItemPublishValidationError": "pyrit.output.work_item_publisher.errors",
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
