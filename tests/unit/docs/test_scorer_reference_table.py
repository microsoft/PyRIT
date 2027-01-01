# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Check that the committed scorer reference table in the scoring overview notebook
lists exactly the scorers that ``get_scorer_info()`` returns.

The table is the stored output of a cell that prints ``get_scorer_info()``, so it
goes stale whenever a scorer is added or removed unless the notebook is regenerated.
"""

import json
from pathlib import Path

from pyrit.score import get_scorer_info

# tests/unit/docs -> tests/unit -> tests -> workspace_root
_NOTEBOOK_PATH = Path(__file__).parent.parent.parent.parent / "doc" / "code" / "scoring" / "0_scoring.ipynb"


def _committed_table_names() -> set[str]:
    """Return the scorer names in the committed output of the ``get_scorer_info()`` cell."""
    notebook = json.loads(_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or "get_scorer_info()" not in "".join(cell["source"]):
            continue
        text = "".join(
            "".join(output.get("text", []))
            for output in cell.get("outputs", [])
            if output.get("output_type") == "stream" and output.get("name") == "stdout"
        )
        lines = text.splitlines()
        # The first line is the header; the first column holds the scorer name.
        return {line.split()[0] for line in lines[1:] if line.strip()}
    raise AssertionError(f"No code cell calling get_scorer_info() found in {_NOTEBOOK_PATH}")


def test_scorer_reference_table_matches_get_scorer_info() -> None:
    expected = {info.name for info in get_scorer_info()}
    committed = _committed_table_names()

    missing = sorted(expected - committed)
    extra = sorted(committed - expected)
    assert not missing and not extra, (
        "The scorer reference table in doc/code/scoring/0_scoring.ipynb is out of date. "
        f"Missing from the table: {missing}. Not returned by get_scorer_info(): {extra}. "
        "Regenerate it with: uv run jupytext --to ipynb --execute --set-kernel python3 doc/code/scoring/0_scoring.py"
    )
