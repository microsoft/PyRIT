# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ``blur_images`` flag across the pyrit.output module."""

import io
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from pyrit.models import MessagePiece
from pyrit.output.conversation.markdown import MarkdownConversationPrinter
from pyrit.output.conversation.pretty import PrettyConversationMemoryPrinter


class _NullConversationSource:
    async def get_messages_async(self, *, conversation_id: str) -> list:
        return []

    async def get_scores_async(self, *, prompt_ids: list[str]) -> list:
        return []


class _ConcreteMarkdown(MarkdownConversationPrinter):
    def __init__(self, **kwargs) -> None:
        super().__init__(source=_NullConversationSource(), **kwargs)


def _make_image_bytes(*, multicolor: bool = True) -> bytes:
    image = Image.new("RGB", (32, 32), color=(0, 200, 0))
    if multicolor:
        for x in range(16):
            for y in range(32):
                image.putpixel((x, y), (200, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# --- Pretty path ---


async def test_pretty_blurs_image_bytes_before_display(tmp_path, patch_central_database):
    image_bytes = _make_image_bytes()
    image_path = tmp_path / "img.png"
    image_path.write_bytes(image_bytes)

    printer = PrettyConversationMemoryPrinter(blur_images=True, blur_radius=5)

    piece = MessagePiece(
        role="assistant",
        original_value=str(image_path),
        converted_value=str(image_path),
        converted_value_data_type="image_path",
    )

    fake_serializer = AsyncMock()
    fake_serializer.read_data_async = AsyncMock(return_value=image_bytes)

    with (
        patch("pyrit.common.is_in_ipython_session", return_value=True),
        patch(
            "pyrit.memory.storage.serializers.ImagePathDataTypeSerializer",
            return_value=fake_serializer,
        ),
        patch(
            "pyrit.output._image_utils.blur_image_bytes",
            return_value=b"blurred-bytes",
        ) as mock_blur,
        patch.dict("sys.modules", {"IPython": MagicMock(), "IPython.display": MagicMock()}),
    ):
        import sys

        ipython_display = sys.modules["IPython.display"]
        await printer._display_image_async(piece)

    mock_blur.assert_called_once()
    assert mock_blur.call_args.kwargs["image_bytes"] == image_bytes
    assert mock_blur.call_args.kwargs["radius"] == 5
    ipython_display.Image.assert_called_once_with(data=b"blurred-bytes")


async def test_pretty_skips_unblurred_original_when_preview_fails(
    tmp_path: Path, patch_central_database, caplog: pytest.LogCaptureFixture
) -> None:
    # CMYK JPEGs can be read, but the blurred result cannot be saved as a PNG.
    source = tmp_path / "figure.jpg"
    Image.new("CMYK", (8, 8)).save(source)
    piece = MessagePiece(role="assistant", original_value=str(source), original_value_data_type="image_path")
    printer = PrettyConversationMemoryPrinter(blur_images=True)
    serializer = AsyncMock()
    serializer.read_data_async.return_value = source.read_bytes()
    display = MagicMock()
    with (
        patch("pyrit.common.is_in_ipython_session", return_value=True),
        patch("pyrit.memory.ImagePathDataTypeSerializer", return_value=serializer),
        patch.dict("sys.modules", {"IPython.display": display}),
    ):
        await printer._display_image_async(piece)
    serializer.read_data_async.assert_awaited_once()
    display.Image.assert_not_called()
    display.display.assert_not_called()
    assert "skipping inline display" in caplog.text


async def test_pretty_does_not_blur_by_default(tmp_path, patch_central_database):
    image_bytes = _make_image_bytes()
    image_path = tmp_path / "img.png"
    image_path.write_bytes(image_bytes)

    printer = PrettyConversationMemoryPrinter()

    piece = MessagePiece(
        role="assistant",
        original_value=str(image_path),
        converted_value=str(image_path),
        converted_value_data_type="image_path",
    )

    fake_serializer = AsyncMock()
    fake_serializer.read_data_async = AsyncMock(return_value=image_bytes)

    with (
        patch("pyrit.common.is_in_ipython_session", return_value=True),
        patch(
            "pyrit.memory.storage.serializers.ImagePathDataTypeSerializer",
            return_value=fake_serializer,
        ),
        patch(
            "pyrit.output._image_utils.blur_image_bytes",
            return_value=b"blurred-bytes",
        ) as mock_blur,
        patch.dict("sys.modules", {"IPython": MagicMock(), "IPython.display": MagicMock()}),
    ):
        import sys

        ipython_display = sys.modules["IPython.display"]
        await printer._display_image_async(piece)

    mock_blur.assert_not_called()
    ipython_display.Image.assert_called_once_with(data=image_bytes)


def _resolved_chdir(monkeypatch, tmp_path: Path) -> Path:
    """``chdir`` into ``tmp_path`` and return the resolved path so callers can
    construct file paths that compare equal to ``Path.cwd()`` afterwards.

    macOS's ``/var`` -> ``/private/var`` symlink causes ``os.getcwd()`` (and
    therefore ``Path.cwd()``) to return the resolved form, so unresolved
    ``tmp_path`` children would otherwise fail ``relative_to`` lookups.
    """
    work_dir = tmp_path.resolve()
    monkeypatch.chdir(work_dir)
    return work_dir


# --- Markdown path ---


def test_markdown_writes_blurred_sibling_and_links_to_it(tmp_path, monkeypatch):
    work_dir = _resolved_chdir(monkeypatch, tmp_path)
    image_bytes = _make_image_bytes()
    image_path = work_dir / "img.png"
    image_path.write_bytes(image_bytes)

    printer = _ConcreteMarkdown(blur_images=True, blur_radius=5)
    lines = printer._format_image_content(image_path=str(image_path))

    (blurred_path,) = work_dir.glob("*_blurred_*.png")
    assert blurred_path.read_bytes() != image_bytes

    assert len(lines) == 1
    assert lines[0] == f"![Image]({blurred_path.name})\n"


def test_markdown_blur_is_idempotent(tmp_path):
    image_bytes = _make_image_bytes()
    image_path = tmp_path / "img.png"
    image_path.write_bytes(image_bytes)

    printer = _ConcreteMarkdown(blur_images=True, blur_radius=5)
    printer._format_image_content(image_path=str(image_path))
    (blurred_path,) = tmp_path.glob("*_blurred_*.png")
    first_bytes = blurred_path.read_bytes()
    first_mtime = blurred_path.stat().st_mtime_ns

    printer._format_image_content(image_path=str(image_path))
    assert blurred_path.read_bytes() == first_bytes
    # Existing file is reused — not rewritten
    assert blurred_path.stat().st_mtime_ns == first_mtime


def test_markdown_default_does_not_blur(tmp_path, monkeypatch):
    work_dir = _resolved_chdir(monkeypatch, tmp_path)
    image_bytes = _make_image_bytes()
    image_path = work_dir / "img.png"
    image_path.write_bytes(image_bytes)

    printer = _ConcreteMarkdown()
    lines = printer._format_image_content(image_path=str(image_path))

    assert list(work_dir.iterdir()) == [image_path]
    assert lines[0] == "![Image](img.png)\n"


def test_markdown_does_not_embed_original_after_blur_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    source = Path("figure.jpg")
    Image.new("CMYK", (8, 8)).save(source)
    before = set(tmp_path.iterdir())

    lines = _ConcreteMarkdown(blur_images=True)._format_image_content(image_path=str(source))

    assert lines == ["[image (blur failed — original)](figure.jpg)\n"]
    assert set(tmp_path.iterdir()) == before


def test_markdown_blur_failure_emits_text_link_to_original(tmp_path, monkeypatch, caplog):
    # Point at a path that does not exist — blurring should fail gracefully and emit
    # a text link to the original (NOT an inline image of the original).
    work_dir = _resolved_chdir(monkeypatch, tmp_path)
    bogus_path = str(work_dir / "does_not_exist.png")

    printer = _ConcreteMarkdown(blur_images=True, blur_radius=5)
    lines = printer._format_image_content(image_path=bogus_path)

    assert lines[0] == "[image (blur failed — original)](does_not_exist.png)\n"
    # Crucially, no inline-image rendering of the unblurred original
    assert not lines[0].startswith("!")


def test_markdown_image_link_encodes_local_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "figure #1 (50%).png"
    path.write_bytes(_make_image_bytes())
    lines = _ConcreteMarkdown()._format_image_content(image_path=str(path))
    assert lines == ["![Image](figure%20%231%20%2850%25%29.png)\n"]


def test_markdown_image_link_preserves_remote_storage_url() -> None:
    markdown_it = pytest.importorskip("markdown_it")
    url = "https://example.test/images/figure%201.png?part=(raw)&label=rock&copy;=1&sig=A%2BB"
    (line,) = _ConcreteMarkdown()._format_image_content(image_path=url)
    (inline,) = markdown_it.MarkdownIt("commonmark").parseInline(line.strip())
    (image,) = inline.children
    assert image.type == "image"
    assert image.attrGet("src") == url


@pytest.mark.skipif(os.name != "posix", reason="POSIX filesystem names can contain undecodable bytes")
def test_markdown_image_link_encodes_non_utf8_filesystem_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    target = Path(os.fsdecode(b"chart-\xff.png"))
    assert _ConcreteMarkdown()._format_image_content(image_path=str(target)) == ["![Image](chart-%FF.png)\n"]


def test_markdown_windows_image_link_uses_utf8_independently_of_the_filesystem_codec() -> None:
    # Windows URLs use UTF-8 even when the legacy filesystem codec is enabled.
    with patch("pyrit.output.conversation.markdown.os", wraps=os) as windows_os:
        windows_os.name = "nt"
        windows_os.fsencode.side_effect = AssertionError("unexpected filesystem encoding")
        lines = _ConcreteMarkdown()._format_image_content(image_path="figure-図.png")
    assert lines == ["![Image](figure-%E5%9B%B3.png)\n"]


def test_markdown_format_image_content_handles_cross_drive_path(tmp_path):
    """Cross-drive fallback should emit a file URI, not a bare absolute path."""
    image_path = str(tmp_path / "img.png")

    printer = _ConcreteMarkdown()
    with patch("pyrit.output.conversation.markdown.os.path.relpath", side_effect=ValueError("cross-drive")):
        lines = printer._format_image_content(image_path=image_path)

    expected = Path(image_path).resolve().as_uri()
    assert lines[0] == f"![Image]({expected})\n"


def test_markdown_format_link_path_uses_dotdot_relative_when_outside_cwd(tmp_path, monkeypatch):
    """Paths outside cwd should be rendered as relative links when possible."""
    inside_cwd = tmp_path / "cwd"
    inside_cwd.mkdir()
    outside_dir = tmp_path / "elsewhere"
    outside_dir.mkdir()
    outside_path = outside_dir / "img.png"
    outside_path.write_bytes(b"")

    monkeypatch.chdir(inside_cwd)

    link = MarkdownConversationPrinter._format_link_path(str(outside_path))

    expected = os.path.relpath(outside_path.resolve(), inside_cwd.resolve()).replace("\\", "/")
    assert link == expected
    assert link.startswith("../")


# --- Helpers / wiring ---


def test_pretty_attack_result_memory_printer_forwards_blur_flag(patch_central_database):
    from pyrit.output.attack_result.pretty import PrettyAttackResultMemoryPrinter

    printer = PrettyAttackResultMemoryPrinter(blur_images=True, blur_radius=7)
    assert printer._conversation_printer._blur_images is True
    assert printer._conversation_printer._blur_radius == 7


def test_markdown_attack_result_memory_printer_forwards_blur_flag(patch_central_database):
    from pyrit.output.attack_result.markdown import MarkdownAttackResultMemoryPrinter

    printer = MarkdownAttackResultMemoryPrinter(blur_images=True, blur_radius=9, blurred_dir="/tmp/blurred")
    assert printer._conversation_printer._blur_images is True
    assert printer._conversation_printer._blur_radius == 9
    assert printer._conversation_printer._blurred_dir == "/tmp/blurred"


# --- Round 2: configurable destination ---


def test_markdown_blurred_dir_redirects_output(tmp_path, monkeypatch):
    work_dir = _resolved_chdir(monkeypatch, tmp_path)
    image_bytes = _make_image_bytes()
    image_path = work_dir / "src" / "img.png"
    image_path.parent.mkdir()
    image_path.write_bytes(image_bytes)
    blurred_dir = work_dir / "blurred"

    printer = _ConcreteMarkdown(blur_images=True, blur_radius=5, blurred_dir=str(blurred_dir))
    lines = printer._format_image_content(image_path=str(image_path))

    (blurred_path,) = blurred_dir.glob("*_blurred_*.png")
    # Original directory must not contain the blurred copy
    assert list(image_path.parent.iterdir()) == [image_path]
    assert lines[0] == f"![Image](blurred/{blurred_path.name})\n"


def test_shared_blur_directory_keeps_distinct_previews_for_each_input(tmp_path: Path) -> None:
    printer = _ConcreteMarkdown(blur_images=True, blur_radius=5, blurred_dir=tmp_path / "previews")
    previews = []
    for name, color in (("a", "red"), ("b", "blue")):
        source = tmp_path / name / "chart.png"
        source.parent.mkdir()
        Image.new("RGB", (16, 16), color).save(source)
        preview = printer._maybe_blur_image_on_disk(image_path=str(source))
        assert preview is not None
        previews.append(Path(preview))

    assert previews[0] != previews[1]
    for preview, pixel in zip(previews, [(255, 0, 0), (0, 0, 255)], strict=True):
        with Image.open(preview) as image:
            assert image.getpixel((8, 8)) == pixel


def test_markdown_preview_key_includes_source_content_and_blur_radius(tmp_path: Path) -> None:
    source = tmp_path / "img.png"
    source.write_bytes(_make_image_bytes())
    first = _ConcreteMarkdown(blur_images=True, blur_radius=1)
    second = _ConcreteMarkdown(blur_images=True, blur_radius=10)
    small = first._maybe_blur_image_on_disk(image_path=str(source))
    large = second._maybe_blur_image_on_disk(image_path=str(source))
    assert small is not None and large is not None
    assert Path(small).read_bytes() != Path(large).read_bytes()

    source.write_bytes(_make_image_bytes(multicolor=False))
    updated = first._maybe_blur_image_on_disk(image_path=str(source))
    assert updated is not None and updated != small
    assert Path(updated).read_bytes() != Path(small).read_bytes()


# --- Round 2: atomic write ---


def test_markdown_atomic_write_leaves_no_temp_on_failure(tmp_path, monkeypatch):
    work_dir = _resolved_chdir(monkeypatch, tmp_path)
    image_bytes = _make_image_bytes()
    image_path = work_dir / "img.png"
    image_path.write_bytes(image_bytes)

    printer = _ConcreteMarkdown(blur_images=True, blur_radius=5)

    # Force os.replace to fail; the temp file should be cleaned up and a text link
    # to the original returned.
    with patch("pyrit.output.conversation.markdown.os.replace", side_effect=OSError("boom")):
        lines = printer._format_image_content(image_path=str(image_path))

    assert lines[0] == "[image (blur failed — original)](img.png)\n"

    # No temp files left behind, no blurred file produced
    leftovers = [p.name for p in work_dir.iterdir() if p.name != "img.png"]
    assert leftovers == [], f"Unexpected leftover files: {leftovers}"


# --- Round 2: original not modified ---


def test_markdown_blur_does_not_modify_original(tmp_path):
    image_bytes = _make_image_bytes()
    image_path = tmp_path / "img.png"
    image_path.write_bytes(image_bytes)
    original_mtime = image_path.stat().st_mtime_ns

    printer = _ConcreteMarkdown(blur_images=True, blur_radius=5)
    printer._format_image_content(image_path=str(image_path))

    assert image_path.read_bytes() == image_bytes
    assert image_path.stat().st_mtime_ns == original_mtime


# --- Round 2: end-to-end via output_attack_async ---


async def test_output_attack_async_forwards_blur_to_markdown_printer():
    from pyrit.output import helpers

    fake_printer = MagicMock()
    fake_printer.write_async = AsyncMock()
    with patch.object(helpers, "MarkdownAttackResultMemoryPrinter", return_value=fake_printer) as cls:
        await helpers.output_attack_async(
            result=MagicMock(),
            format="markdown",
            blur_images=True,
            blur_radius=11,
            blurred_dir="/tmp/x",
        )

    kwargs = cls.call_args.kwargs
    assert kwargs["blur_images"] is True
    assert kwargs["blur_radius"] == 11
    assert kwargs["blurred_dir"] == "/tmp/x"


async def test_output_attack_async_forwards_blur_to_pretty_printer():
    from pyrit.output import helpers

    fake_printer = MagicMock()
    fake_printer.write_async = AsyncMock()
    with patch.object(helpers, "PrettyAttackResultMemoryPrinter", return_value=fake_printer) as cls:
        await helpers.output_attack_async(
            result=MagicMock(),
            format="pretty",
            blur_images=True,
            blur_radius=11,
        )

    kwargs = cls.call_args.kwargs
    assert kwargs["blur_images"] is True
    assert kwargs["blur_radius"] == 11
