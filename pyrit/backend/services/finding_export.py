# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Selected findings of an Operation as a Word or Markdown section to copy into a report."""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from urllib.parse import quote, urlencode
from uuid import UUID

from pydantic import AnyHttpUrl

from pyrit.backend.models.operations import (
    MAX_EXPORT_FINDINGS,
    FindingExportFormat,
    FindingExportRequest,
)
from pyrit.models import ResolvedFindingEvidence
from pyrit.output import build_finding_report, build_finding_selection_async
from pyrit.output.finding_report.markdown import MarkdownFindingReportPrinter
from pyrit.output.finding_report.report import FindingReport
from pyrit.output.finding_report.word import WordFindingReportFormat
from pyrit.setup.finding_fields import get_active_finding_fields

_MARKDOWN_MEDIA_TYPE = "text/markdown; charset=utf-8"
_DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@dataclass(frozen=True)
class FindingExportFile:
    """A generated findings document and the name to download it as."""

    content: bytes
    media_type: str
    filename: str


async def export_findings_async(*, operation_id: UUID, request: FindingExportRequest) -> FindingExportFile:
    """
    Build one document of an Operation's selected findings, in the dashboard's listing order, with evidence references.

    Each selected finding includes all of its sub-findings, nested under it oldest first. A sub-finding selected
    without its parent is listed at the top level and names the finding it is part of. Evidence appears as saved
    metadata and dashboard links, without transcripts or media.

    Returns:
        FindingExportFile: The complete document.

    Raises:
        FindingSelectionNotFoundError: If the Operation does not exist, or a selected finding is not in it.
        FindingSelectionTooLargeError: If the findings to include, with sub-findings, exceed ``MAX_EXPORT_FINDINGS``.
    """
    report = await _build_report_async(operation_id=operation_id, request=request)
    now = datetime.now(UTC)
    if request.format == FindingExportFormat.MARKDOWN:
        extension, media_type = "md", _MARKDOWN_MEDIA_TYPE
        content = (await MarkdownFindingReportPrinter().render_async(report)).encode("utf-8")
    else:
        extension, media_type = "docx", _DOCX_MEDIA_TYPE
        content = await asyncio.to_thread(partial(_render_docx, report=report, now=now))
    filename = _export_filename(operation_id=operation_id, extension=extension, now=now)
    return FindingExportFile(content=content, media_type=media_type, filename=filename)


def _export_filename(*, operation_id: UUID, extension: str, now: datetime) -> str:
    """
    Name a download after its Operation ID, with the time in labelled UTC.

    Browsers save under the dashboard's own name, which uses the Operation name and the user's local time instead.

    Returns:
        str: For example ``copyrit-findings-c1e5502b-91f6-4d65-b182-4b028c7a75f6-2026-10-22-1658-utc.docx``.
    """
    return f"copyrit-findings-{operation_id}-{now.astimezone(UTC):%Y-%m-%d-%H%M}-utc.{extension}"


async def _build_report_async(*, operation_id: UUID, request: FindingExportRequest) -> FindingReport:
    fields = get_active_finding_fields()
    selection = await build_finding_selection_async(
        operation_id=operation_id, finding_ids=request.finding_ids, fields=fields, max_findings=MAX_EXPORT_FINDINGS
    )
    return build_finding_report(
        selection=selection,
        fields=fields,
        link_for=partial(_conversation_link, dashboard_origin=request.dashboard_origin),
    )


def _conversation_link(  # pyrit-keyword-only-exempt build_finding_report link_for (resolved, conversation_id)
    resolved: ResolvedFindingEvidence, conversation_id: str, *, dashboard_origin: AnyHttpUrl
) -> str:
    """
    Build the dashboard route that opens evidence's conversation and returns to the evidence.

    Returns:
        str: The absolute link, matching the dashboard's ``attackConversationRoutePath``; both are tested against
            ``frontend/src/utils/attackConversationRoute.cases.json``.
    """
    path = (
        f"/attack/chat/{_encode_segment(str(resolved.evidence.attack_result_id))}"
        f"/conversations/{_encode_segment(conversation_id)}"
    )
    query = {"scenarioResultId": str(resolved.scenario_result_id)} if resolved.scenario_result_id else {}
    query["findingEvidenceId"] = str(resolved.evidence.id)
    return f"{str(dashboard_origin).rstrip('/')}{path}?{urlencode(query)}"


def _encode_segment(value: str) -> str:
    # The same characters JavaScript's encodeURIComponent leaves unescaped.
    return quote(value, safe="!*'()")


def _render_docx(*, report: FindingReport, now: datetime) -> bytes:
    return WordFindingReportFormat(created_at=now).render_report(report)
