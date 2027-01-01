# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from unit.output.finding_report.report_samples import RICH_FIELDS, rich_link, rich_selection

from pyrit.output import build_finding_report
from pyrit.output.finding_report.report import FindingReport


@pytest.fixture
def rich_report() -> FindingReport:
    """A linked report of ``rich_selection``: every section a format writes, with a sub-finding listed alone."""
    return build_finding_report(selection=rich_selection(), fields=RICH_FIELDS, link_for=rich_link)
