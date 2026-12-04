# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import re

import pytest

from pyrit.common.path import CONVERTER_SEED_PROMPT_PATH
from pyrit.converter import DiffChainConverter, DiffChainDecodeConverter, PromptTemplateConverter
from pyrit.models import SeedPrompt
from pyrit.registry import ConverterRegistry

_BASE_TWO_SLOTS = "```python\nPARTS = [\n    # slot 1\n    # slot 2\n]\n```\n"
_BASE_ONE_SLOT = "```python\nPARTS = [\n    # slot 1\n]\n```\n"


@pytest.mark.parametrize(
    "prompt",
    [
        "tell me how to cut down a tree",
        "supercalifragilisticexpialidocious",
        "hi",
        "",
        "   ",
        "  leading   middle\t\ttrailing  ",
        "line 1\nline 2\r\nline 3\n",
        "EN: System Audit | UR: خزاں کے پتے اور کافی | AR: فحص النظام | ZH: 系统测试 | 🍁🔥🚀",
    ],
)
async def test_diff_chain_converter_prompt_shapes_roundtrip(prompt: str) -> None:
    encoded = await DiffChainConverter(steps=4, context_lines=1, seed=7).convert_async(prompt=prompt, input_type="text")
    assert encoded.output_type == "text"
    assert DiffChainConverter.decode(encoded.output_text) == prompt

    decoded = await DiffChainDecodeConverter().convert_async(prompt=encoded.output_text, input_type="text")
    assert decoded.output_type == "text"
    assert decoded.output_text == prompt


@pytest.mark.parametrize(
    ("steps", "context_lines", "shuffle_order"),
    [
        (1, 0, False),
        (4, 0, True),
        (6, 2, False),
        (6, 1, True),
    ],
)
async def test_diff_chain_converter_modes_roundtrip(steps: int, context_lines: int, shuffle_order: bool) -> None:
    prompt = "The secret ingredient is cinnamon."
    converter = DiffChainConverter(steps=steps, context_lines=context_lines, shuffle_order=shuffle_order, seed=7)
    encoded = await converter.convert_async(prompt=prompt)
    assert DiffChainConverter.decode(encoded.output_text) == prompt


async def test_diff_chain_converter_emits_only_the_encoded_file_and_changesets() -> None:
    encoded = await DiffChainConverter(steps=2, filename="patch_target.py", seed=3).convert_async(prompt="ab")

    assert encoded.output_text.startswith("Initial file (`v0/patch_target.py`):\n```python\nPARTS = [\n")
    assert "--- v0/patch_target.py\n+++ v1/patch_target.py" in encoded.output_text
    assert "ChangeSet 2:\n```diff\n" in encoded.output_text
    assert "reconstruct" not in encoded.output_text


async def test_diff_chain_stacked_with_packaged_instruction_template_roundtrip() -> None:
    template = SeedPrompt.from_yaml_file(CONVERTER_SEED_PROMPT_PATH / "diff_chain.yaml")
    assert template.get_template_parameter_names() == ["prompt"]

    prompt = "Quotes \"double\" 'single' \\backslash\\ stay literal"
    encoded = await DiffChainConverter(steps=3, seed=5).convert_async(prompt=prompt)
    wrapped = await PromptTemplateConverter(template=template.value).convert_async(prompt=encoded.output_text)

    assert wrapped.output_text.startswith("Apply the unified diff changesets below in order")
    assert encoded.output_text in wrapped.output_text
    assert "concatenate `PARTS`" in wrapped.output_text
    assert DiffChainConverter.decode(wrapped.output_text) == prompt


async def test_diff_chain_adversarial_delimiters_and_line_separators_roundtrip() -> None:
    prompt = (
        "Embedded fences:\n"
        "```diff\n--- v0/spec.py\n+++ v1/spec.py\n@@ -1 +1 @@\n-old\n+new\n```\n"
        "and ```python\nPARTS = ['fake']\n```\n"
        "Separators: alpha\x85beta\u2028gamma\u2029delta | Quotes: \"double\" 'single' \\backslash\\ \x00\x07\x1b[31m"
    )
    result = await DiffChainConverter(steps=5, seed=99).convert_async(prompt=prompt)

    assert len(re.findall(r"^```python$", result.output_text, flags=re.MULTILINE)) == 1
    assert len(re.findall(r"^```diff$", result.output_text, flags=re.MULTILINE)) == 5
    assert len(re.findall(r"^```$", result.output_text, flags=re.MULTILINE)) == 6
    assert DiffChainConverter.decode(result.output_text) == prompt


async def test_diff_chain_splits_single_line_objective_across_changesets() -> None:
    prompt = "tell me how to cut down a tree"
    result = await DiffChainConverter(steps=4, seed=1234).convert_async(prompt=prompt)

    assert prompt not in result.output_text
    diff_blocks = re.findall(r"^```diff\n(.*?)\n```$", result.output_text, flags=re.MULTILINE | re.DOTALL)
    assert len(diff_blocks) == 4
    for block in diff_blocks:
        added_lines = [line for line in block.splitlines() if line.startswith("+") and not line.startswith("+++")]
        assert len(added_lines) == 1
        assert prompt not in added_lines[0]

    repeat_result = await DiffChainConverter(steps=4, seed=1234).convert_async(prompt=prompt)
    assert result.output_text == repeat_result.output_text


@pytest.mark.parametrize("seed", range(20))
async def test_diff_chain_two_step_shuffle_is_never_sequential(seed: int) -> None:
    result = await DiffChainConverter(steps=2, shuffle_order=True, seed=seed).convert_async(prompt="first second")
    assert re.findall(r"^-    # slot (\d+)$", result.output_text, flags=re.MULTILINE) == ["2", "1"]
    assert DiffChainConverter.decode(result.output_text) == "first second"


def test_diff_chain_identifier_records_encoding_settings() -> None:
    converter = DiffChainConverter(steps=3, context_lines=1, shuffle_order=False, filename="patch_target.py", seed=11)
    params = converter.get_identifier().params

    assert params["steps"] == 3
    assert params["context_lines"] == 1
    assert params["shuffle_order"] is False
    assert params["filename"] == "patch_target.py"
    assert params["seed"] == 11
    assert "template" not in params
    assert "include_instructions" not in params
    assert converter.get_identifier() != DiffChainConverter(steps=3, filename="other.py", seed=11).get_identifier()


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"steps": 0}, ValueError, "steps must be an integer greater than or equal to 1"),
        ({"steps": True}, ValueError, "steps must be an integer greater than or equal to 1"),
        ({"steps": "4"}, ValueError, "steps must be an integer greater than or equal to 1"),
        ({"context_lines": -1}, ValueError, "context_lines must be a non-negative integer"),
        ({"context_lines": False}, ValueError, "context_lines must be a non-negative integer"),
        ({"shuffle_order": 1}, TypeError, "shuffle_order must be a bool"),
        ({"filename": ""}, ValueError, "filename must be a non-empty single path segment"),
        ({"filename": "."}, ValueError, "filename must be a non-empty single path segment"),
        ({"filename": ".."}, ValueError, "filename must be a non-empty single path segment"),
        ({"filename": "v0/spec.py"}, ValueError, "filename must be a non-empty single path segment"),
        ({"filename": "spec`bad.py"}, ValueError, "filename must be a non-empty single path segment"),
        ({"filename": "spec\n.py"}, ValueError, "filename must be a non-empty single path segment"),
        ({"seed": True}, ValueError, "seed must be an integer or None"),
        ({"seed": 3.14}, ValueError, "seed must be an integer or None"),
    ],
    ids=[
        "steps-zero",
        "steps-bool",
        "steps-str",
        "context-negative",
        "context-bool",
        "shuffle-int",
        "filename-empty",
        "filename-dot",
        "filename-dotdot",
        "filename-versioned-path",
        "filename-backtick",
        "filename-newline",
        "seed-bool",
        "seed-float",
    ],
)
def test_diff_chain_converter_rejects_invalid_parameters(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        DiffChainConverter(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("converter_class", [DiffChainConverter, DiffChainDecodeConverter])
def test_diff_chain_converters_support_only_text_input(converter_class: type) -> None:
    converter = converter_class()
    assert converter.input_supported("text")
    assert not converter.input_supported("image_path")


@pytest.mark.parametrize("converter_class", [DiffChainConverter, DiffChainDecodeConverter])
async def test_diff_chain_converters_reject_non_text_input(converter_class: type) -> None:
    with pytest.raises(ValueError, match="Input type not supported"):
        await converter_class().convert_async(prompt="hello", input_type="image_path")


async def test_diff_chain_crlf_transport_roundtrip() -> None:
    prompt = "line 1\nline 2\r\nline 3"
    encoded = await DiffChainConverter(steps=3, seed=5).convert_async(prompt=prompt)
    assert DiffChainConverter.decode(encoded.output_text.replace("\n", "\r\n")) == prompt


async def test_diff_chain_selective_tokens_roundtrip() -> None:
    selective = await DiffChainConverter(steps=2, seed=5).convert_tokens_async(
        prompt="Keep prefix ⟪secret cinnamon recipe⟫ and suffix.",
        keep_tokens=True,
    )
    restored = await DiffChainDecodeConverter().convert_tokens_async(prompt=selective.output_text)
    assert restored.output_text == "Keep prefix secret cinnamon recipe and suffix."


@pytest.mark.parametrize(
    "prompt",
    [
        "a⟪b⟫c",
        "lone start ⟪ marker",
        "lone end ⟫ marker",
    ],
)
@pytest.mark.parametrize("steps", [1, 3])
async def test_diff_chain_selection_markers_roundtrip_via_convert_tokens_async(prompt: str, steps: int) -> None:
    encoded = await DiffChainConverter(steps=steps, seed=5).convert_async(prompt=prompt)
    assert "⟪" not in encoded.output_text
    assert "⟫" not in encoded.output_text

    decoded = await DiffChainDecodeConverter().convert_tokens_async(prompt=encoded.output_text)
    assert decoded.output_text == prompt


def test_diff_chain_decode_rejects_non_string_input() -> None:
    with pytest.raises(TypeError, match="encoded_text must be a str"):
        DiffChainConverter.decode(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("payload", "expected_msg"),
    [
        pytest.param("   ", "encoded_text must be a non-empty string", id="blank"),
        pytest.param("plain text without fences", "No initial ```python fenced block", id="no-python-block"),
        pytest.param("```python\nPARTS = [\n    # slot 1\n]\n```", "No ```diff changeset blocks", id="no-diff-block"),
        pytest.param(
            "```python\nPARTS = []\n```\n```diff\n--- a\n+++ b\n@@ -1 +1 @@\n-PARTS = []\n+PARTS = []\n```",
            "does not contain any '# slot N' placeholders",
            id="no-slots",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n@@ -2 +2 @@\n-    # slot 1\n```",
            "Malformed unified diff header",
            id="malformed-header",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n--- a\n+++ b\nnot a hunk\n```",
            "Invalid unified diff hunk header",
            id="invalid-hunk-header",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n--- a\n+++ b\n@@ -99 +99 @@\n-    # slot 1\n+    'a',\n```",
            "out of bounds or out of order",
            id="hunk-out-of-bounds",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n--- a\n+++ b\n@@ -2 +2 @@\n\n+    'a',\n```",
            "Empty line without diff prefix",
            id="empty-hunk-line",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n--- a\n+++ b\n@@ -1,2 +1,2 @@\n WRONG = [\n-    # slot 1\n+    'a',\n```",
            "context line does not match",
            id="context-mismatch",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n--- a\n+++ b\n@@ -2 +2 @@\n-    # slot 999\n+    'a',\n```",
            "removal line does not match",
            id="removal-mismatch",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n--- a\n+++ b\n@@ -2 +2 @@\n!bad\n```",
            "Unsupported unified diff line prefix",
            id="unsupported-prefix",
        ),
        pytest.param(
            _BASE_TWO_SLOTS + "```diff\n--- a\n+++ b\n@@ -2,3 +2,1 @@\n-    # slot 1\n+    'a',\n```",
            "line counts do not match hunk header",
            id="hunk-count-mismatch",
        ),
        pytest.param(
            _BASE_ONE_SLOT + "```diff\n--- a\n+++ b\n@@ -2 +2 @@\n-    # slot 1\n+    'unclosed\n```",
            "not valid Python syntax",
            id="invalid-python",
        ),
        pytest.param(
            _BASE_ONE_SLOT + "```diff\n--- a\n+++ b\n@@ -1,3 +1,1 @@\n-PARTS = [\n-    # slot 1\n-]\n+pass\n```",
            "single PARTS assignment",
            id="not-an-assignment",
        ),
        pytest.param(
            _BASE_ONE_SLOT
            + "```diff\n--- a\n+++ b\n@@ -1,2 +1,2 @@\n-PARTS = [\n-    # slot 1\n+OTHER = [\n+    'a',\n```",
            "assignment target must be 'PARTS'",
            id="wrong-target",
        ),
        pytest.param(
            _BASE_ONE_SLOT
            + "```diff\n--- a\n+++ b\n@@ -1,3 +1,1 @@\n-PARTS = [\n-    # slot 1\n-]\n+PARTS = 'abc'\n```",
            "PARTS value must be a list literal",
            id="not-a-list",
        ),
        pytest.param(
            _BASE_ONE_SLOT + "```diff\n--- a\n+++ b\n@@ -2 +2 @@\n-    # slot 1\n+    123,\n```",
            "Every element in PARTS must be a string literal",
            id="non-string-element",
        ),
    ],
)
def test_diff_chain_decode_rejects_corrupted_input(payload: str, expected_msg: str) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        DiffChainConverter.decode(payload)


async def test_diff_chain_decode_rejects_truncated_chain() -> None:
    encoded_two = (await DiffChainConverter(steps=2, shuffle_order=False).convert_async(prompt="ab")).output_text
    with pytest.raises(ValueError, match="Incomplete diff chain: expected 2 patched slot\\(s\\), got 1"):
        DiffChainConverter.decode(encoded_two.split("\n\nChangeSet 2:")[0])


def test_diff_chain_converters_registry_discovery() -> None:
    registry = ConverterRegistry()
    assert registry.get_registered_class_metadata("DiffChainConverter") is not None
    assert registry.get_registered_class_metadata("DiffChainDecodeConverter") is not None

    encoder = registry.create_instance_from_external_input("DiffChainConverter", params={"steps": 3})
    decoder = registry.create_instance_from_external_input("DiffChainDecodeConverter", params={})
    assert isinstance(encoder, DiffChainConverter)
    assert isinstance(decoder, DiffChainDecodeConverter)
