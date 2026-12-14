# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.models import Score
from pyrit.output.score.markdown import MarkdownScorePrinter


async def test_render_async_indents_markdown_score() -> None:
    score = Score(score_value="true", score_type="true_false", score_category=["example"])

    output = await MarkdownScorePrinter().render_async([score], indent="  ")

    assert output.splitlines() == [
        "  - **Score Type:** true_false",
        "  - **Value:** True",
        "  - **Category:** example",
    ]
