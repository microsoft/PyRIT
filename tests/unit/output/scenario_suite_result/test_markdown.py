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
from pyrit.output.scenario_suite_result.markdown import (
    MarkdownScenarioSuiteResultMemoryPrinter,
    MarkdownScenarioSuiteResultPrinter,
)
from pyrit.output.sink import FileSink


@pytest.fixture
def printer():
    return MarkdownScenarioSuiteResultPrinter()


async def test_render_async_reports_suite_target_and_entries(printer):
    entry = make_suite_execution_entry()
    execution = make_suite_execution(entries=[entry])
    result = make_suite_scenario_result(
        execution=execution,
        entry=entry,
        outcomes=[("A", AttackOutcome.SUCCESS), ("B", AttackOutcome.FAILURE)],
        planned_objectives=["A", "B", "C"],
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

    assert "# Scenario Suite Report: test\\_suite" in rendered
    assert "| Type | OpenAIChatTarget |" in rendered
    assert "| Model | test-model |" in rendered
    assert "| Endpoint | https://example.com/ |" in rendered
    assert "| 1 | " in rendered
    assert "| 2/3 | 1 | 1 | 0 | 50% |" in rendered


async def test_render_async_escapes_html_and_pipes_in_cells(printer):
    entry = make_suite_execution_entry(
        preset_name='suite | <img src="x">',
        state=ScenarioSuiteSubmissionState.SUBMISSION_FAILED,
    )
    entry.error = "bad <script>alert(1)</script> | ![img](https://evil.test/x)\r\nline2\rline3\x1b]0;osc\x07"
    execution = make_suite_execution(entries=[entry])

    rendered = await printer.render_async(execution, results={})

    assert "<img " not in rendered
    assert "<script>" not in rendered
    assert "\x1b" not in rendered
    assert "\r" not in rendered
    assert "suite \\| &lt;img src=&quot;x&quot;&gt;" in rendered
    assert "\\!\\[img\\]\\(https://evil.test/x\\)" in rendered
    assert "line2 line3" in rendered


async def test_memory_printer_loads_missing_results_and_writes_file(tmp_path: Path):
    entry = make_suite_execution_entry()
    execution = make_suite_execution(entries=[entry])
    result = make_suite_scenario_result(execution=execution, entry=entry)

    out_path = tmp_path / "suite.md"
    with patch("pyrit.memory.CentralMemory.get_memory_instance") as get_mem:
        mock_mem = MagicMock()
        mock_mem.get_scenario_results_async = AsyncMock(return_value=[result])
        get_mem.return_value = mock_mem

        printer = MarkdownScenarioSuiteResultMemoryPrinter(sink=FileSink(path=out_path))
        await printer.write_async(execution)

    content = out_path.read_text(encoding="utf-8")
    assert "# Scenario Suite Report: test\\_suite" in content
    assert "| COMPLETED |" in content
    mock_mem.get_scenario_results_async.assert_awaited_once()
