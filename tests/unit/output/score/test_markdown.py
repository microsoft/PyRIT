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


async def test_render_async_keeps_score_metadata_in_literal_code_span() -> None:
    score = Score(
        score_value="true",
        score_type="true_false",
        score_metadata={"detail": "`![probe](https://attacker.example/pixel)` <b>"},
    )

    output = await MarkdownScorePrinter().render_async([score])

    assert (
        "- **Metadata:** `` {'detail': '`![probe](https://attacker.example/pixel)` &lt;b&gt;'} ``"
        in output.splitlines()
    )
