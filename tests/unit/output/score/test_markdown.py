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
        "- **Metadata:** ``{'detail': '`![probe](https://attacker.example/pixel)` &lt;b&gt;'}``" in output.splitlines()
    )


async def test_render_async_renders_unknown_score_value_with_escaping() -> None:
    score = Score(score_value="opaque <script>alert(1)</script>", score_type="unknown")

    output = await MarkdownScorePrinter().render_async([score])

    assert "- **Score Type:** unknown" in output.splitlines()
    assert "- **Value:** **opaque &lt;script&gt;alert(1)&lt;/script&gt;**" in output.splitlines()
