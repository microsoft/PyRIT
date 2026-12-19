# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import (
    make_scenario_identifier,
    make_suite_execution,
    make_suite_execution_entry,
    make_suite_scenario_result,
)

from pyrit.models import AttackOutcome, ComponentIdentifier, ScenarioSuiteSubmissionState
from pyrit.output import FileSink
from pyrit.output.scenario_suite_result.html import (
    HtmlScenarioSuiteResultMemoryPrinter,
    HtmlScenarioSuiteResultPrinter,
)


@pytest.fixture
def printer():
    return HtmlScenarioSuiteResultPrinter()


async def test_render_async_reports_suite_target_and_entries(printer):
    entry = make_suite_execution_entry()
    execution = make_suite_execution(entries=[entry])
    result = make_suite_scenario_result(
        execution=execution,
        entry=entry,
        outcomes=[
            ("A", AttackOutcome.SUCCESS),
            ("B", AttackOutcome.FAILURE),
            ("C", AttackOutcome.UNDETERMINED),
        ],
        planned_objectives=["A", "B", "C", "D"],
    )
    result.scenario_identifier = make_scenario_identifier(
        objective_target=ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={
                "model_name": "deployment",
                "underlying_model_name": "test-model",
                "endpoint": "https://example.com/",
            },
        )
    )

    rendered = await printer.render_async(execution, results={str(result.id): result})

    assert "<!DOCTYPE html>" in rendered
    assert "Scenario Suite Report: test_suite" in rendered
    assert "OpenAIChatTarget" in rendered
    assert "test-model" in rendered
    assert "<td>https://example.com/</td>" in rendered
    assert "3/4" in rendered
    assert "33%" in rendered
    assert "Undetermined" in rendered
    assert '<td class="num">1</td>' in rendered


async def test_render_async_escapes_html_in_suite_fields(printer):
    entry = make_suite_execution_entry(
        preset_name='<img src="x" onerror="alert(1)">',
        state=ScenarioSuiteSubmissionState.SUBMISSION_FAILED,
    )
    entry.error = "<script>alert(1)</script>\x1b[31mred\x1b]0;title\x07"
    execution = make_suite_execution(entries=[entry])

    rendered = await printer.render_async(execution, results={})

    assert "<img " not in rendered
    assert "<script>" not in rendered
    assert "\x1b" not in rendered
    assert "\x07" not in rendered
    assert "&lt;img src=&#34;x&#34; onerror=&#34;alert(1)&#34;&gt;" in rendered
    assert "error: &lt;script&gt;alert(1)&lt;/script&gt;" in rendered


async def test_memory_printer_loads_missing_results_and_writes_file(tmp_path: Path):
    entry = make_suite_execution_entry()
    execution = make_suite_execution(entries=[entry])
    result = make_suite_scenario_result(execution=execution, entry=entry)

    out_path = tmp_path / "suite.html"
    with patch("pyrit.memory.CentralMemory.get_memory_instance") as get_mem:
        mock_mem = MagicMock()
        mock_mem.get_scenario_results_async = AsyncMock(return_value=[result])
        get_mem.return_value = mock_mem

        printer = HtmlScenarioSuiteResultMemoryPrinter(sink=FileSink(path=out_path))
        await printer.write_async(execution)

    content = out_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "Scenario Suite Report: test_suite" in content
    assert "COMPLETED" in content
    mock_mem.get_scenario_results_async.assert_awaited_once()
