# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import contextlib
import logging
import os
from pathlib import Path
from urllib.parse import quote, quote_from_bytes

from pyrit.models import ComponentIdentifier, Message, MessagePiece, Score
from pyrit.output.conversation.base import ConversationPrinterBase
from pyrit.output.conversation.source import ConversationSource, MemoryConversationSource
from pyrit.output.score.markdown import MarkdownScorePrinter
from pyrit.output.sink import Sink

logger = logging.getLogger(__name__)


class MarkdownConversationPrinter(ConversationPrinterBase):
    """
    Markdown printer for conversation message histories.

    Contains all formatting logic. Subclasses implement ``_get_scores_async``
    for data fetching.
    """

    def __init__(
        self,
        *,
        source: ConversationSource,
        sink: Sink | None = None,
        score_printer: MarkdownScorePrinter | None = None,
        blur_images: bool = False,
        blur_radius: int = 20,
        blurred_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        """
        Initialize the markdown conversation printer.

        Args:
            source (ConversationSource): Data source used to fetch inline scores.
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            score_printer (MarkdownScorePrinter | None): Score printer for inline score rendering.
                Defaults to a new MarkdownScorePrinter with matching sink.
            blur_images (bool): If True, write a blurred copy of each referenced image
                and emit the markdown link pointing at the blurred copy. Defaults to False.

                Note: blurred files are cached by path. If the original image content
                changes but the blurred file already exists, the stale blurred copy
                is reused. Callers are responsible for cleaning up blurred artifacts.
            blur_radius (int): Gaussian blur radius applied when ``blur_images`` is True.
                Defaults to 20.
            blurred_dir (str | PathLike | None): Directory to write blurred copies into.
                When None (default), blurred files are written as ``<stem>_blurred.png``
                next to the original. When set, blurred files are written under this
                directory using the original basename plus ``_blurred.png``.
        """
        super().__init__(sink=sink)
        self._source = source
        self._score_printer = score_printer or MarkdownScorePrinter(sink=sink)
        self._blur_images = blur_images
        self._blur_radius = blur_radius
        self._blurred_dir = os.fspath(blurred_dir) if blurred_dir is not None else None

    async def render_async(
        self,
        messages: list[Message],
        *,
        include_scores: bool = False,
        include_reasoning_summaries: bool = False,
        objective_scorer_identifier: ComponentIdentifier | None = None,
    ) -> str:
        """
        Render a list of messages as markdown and return as a string.

        Args:
            messages (list[Message]): The messages to render.
            include_scores (bool): Whether to include scores. Defaults to False.
            include_reasoning_summaries (bool): Whether to include reasoning summaries. Defaults to False.
            objective_scorer_identifier (ComponentIdentifier | None): With ``include_scores``, show only
                this scorer's score on each piece. Defaults to None (every score).

        Returns:
            str: The rendered conversation markdown text.
        """
        if not messages:
            return "*No messages to display*\n"

        objective_scores = (
            await self._select_objective_scores_async(
                messages=messages, objective_scorer_identifier=objective_scorer_identifier
            )
            if include_scores
            else None
        )
        markdown_lines: list[str] = []
        turn_number = 0

        for message in messages:
            pieces = self._get_renderable_pieces(
                message=message,
                include_reasoning_summaries=include_reasoning_summaries,
            )
            if not pieces:
                continue

            message_role = message.get_piece().api_role

            if message_role == "system":
                markdown_lines.extend(await self._format_system_message_async(pieces=pieces))
            elif message_role == "user":
                turn_number += 1
                markdown_lines.extend(
                    await self._format_user_message_async(
                        pieces=pieces,
                        turn_number=turn_number,
                    )
                )
            else:
                markdown_lines.extend(await self._format_assistant_message_async(pieces=pieces))

            if include_scores:
                markdown_lines.extend(
                    await self._format_message_scores_async(pieces=pieces, objective_scores=objective_scores)
                )

        return "\n".join(markdown_lines)

    async def _format_system_message_async(self, *, pieces: list[MessagePiece]) -> list[str]:
        """
        Format a system message as markdown.

        Args:
            pieces (list[MessagePiece]): The filtered system-message pieces to format.

        Returns:
            list[str]: Markdown strings for the system message.
        """
        lines = ["\n### System Message\n"]
        for piece in pieces:
            lines.extend(await self._format_piece_content_async(piece=piece, show_original=False))
        return lines

    async def _format_user_message_async(
        self,
        *,
        pieces: list[MessagePiece],
        turn_number: int,
    ) -> list[str]:
        """
        Format a user message as markdown with turn numbering.

        Args:
            pieces (list[MessagePiece]): The filtered user-message pieces to format.
            turn_number (int): The conversation turn number.

        Returns:
            list[str]: Markdown strings for the user message.
        """
        lines = [f"\n### Turn {turn_number}\n", "#### User\n"]

        for piece in pieces:
            lines.extend(await self._format_piece_content_async(piece=piece, show_original=True))

        return lines

    async def _format_assistant_message_async(self, *, pieces: list[MessagePiece]) -> list[str]:
        """
        Format an assistant response message as markdown.

        Args:
            pieces (list[MessagePiece]): The filtered assistant-message pieces to format.

        Returns:
            list[str]: Markdown strings for the response message.
        """
        lines: list[str] = []
        piece = pieces[0]
        role_name = piece.api_role.capitalize()
        if piece.is_simulated:
            role_name += " (Simulated)"

        lines.append(f"\n#### {role_name}\n")

        reasoning_rendered = False
        response_heading_rendered = False
        for piece in pieces:
            formatted = await self._format_piece_content_async(piece=piece, show_original=False)
            if self._is_reasoning_piece(piece=piece):
                reasoning_rendered = bool(formatted) or reasoning_rendered
            elif reasoning_rendered and not response_heading_rendered:
                lines.extend(self._format_response_heading())
                response_heading_rendered = True
            lines.extend(formatted)

        return lines

    async def _format_piece_content_async(self, *, piece: MessagePiece, show_original: bool) -> list[str]:
        """
        Format a single piece content based on its data type.

        Args:
            piece (MessagePiece): The message piece to format.
            show_original (bool): Whether to show original value if different.

        Returns:
            list[str]: Markdown lines for this piece.
        """
        if self._is_reasoning_piece(piece=piece):
            return self._format_reasoning_summary(self._get_reasoning_value(piece=piece))
        if piece.converted_value_data_type == "image_path":
            return self._format_image_content(image_path=piece.converted_value)
        if piece.converted_value_data_type == "audio_path":
            return self._format_audio_content(audio_path=piece.converted_value)
        if piece.has_error():
            return self._format_error_content(piece=piece)
        return self._format_text_content(piece=piece, show_original=show_original)

    def _format_reasoning_summary(self, reasoning_value: str) -> list[str]:
        """
        Format a provider-generated reasoning summary as Markdown.

        Args:
            reasoning_value (str): Serialized OpenAI Responses reasoning item.

        Returns:
            list[str]: A labeled Markdown block, or a warning when extraction fails.
        """
        try:
            summary = self._extract_reasoning_summary(reasoning_value)
        except ValueError:
            return [f"> **{self._REASONING_RENDER_WARNING}**\n"]

        if not summary:
            summary = "[No reasoning summary was returned by the provider.]"

        block_lines = [
            "> **💭 Reasoning**",
            "> *Provider-generated summary (not raw chain-of-thought)*",
            *(f"> {line}" if line else ">" for line in summary.splitlines()),
        ]
        return ["\n".join(block_lines) + "\n"]

    @staticmethod
    def _format_response_heading() -> list[str]:
        """
        Format the boundary between reasoning and the model response.

        Returns:
            list[str]: Markdown lines for the response heading.
        """
        return ["**💬 Response**\n"]

    def _format_text_content(self, *, piece: MessagePiece, show_original: bool) -> list[str]:
        """
        Format regular text content.

        Args:
            piece (MessagePiece): The message piece containing the text.
            show_original (bool): Whether to show original value if different.

        Returns:
            list[str]: Markdown lines for the text content.
        """
        lines: list[str] = []

        if show_original and piece.converted_value != piece.original_value:
            lines.append("**Original:**\n")
            lines.append(f"{piece.original_value}\n")
            lines.append("\n**Converted:**\n")

        lines.append(f"{piece.converted_value}\n")

        return lines

    def _format_image_content(self, *, image_path: str) -> list[str]:
        """
        Format image content as markdown.

        When ``blur_images`` is True and the blur succeeds, the markdown links to
        the blurred copy. When ``blur_images`` is True and the blur fails, a
        plain-text link to the original is emitted (not an inline image) so the
        reviewer is not silently exposed to the unblurred image.

        Args:
            image_path (str): The path to the image file.

        Returns:
            list[str]: Markdown lines for the image.
        """
        if self._blur_images:
            blurred = self._maybe_blur_image_on_disk(image_path=image_path)
            if blurred is None:
                # Blur was requested but failed — render a text link, not an inline image.
                link = self._format_link_path(image_path)
                return [f"[image (blur failed — original)]({link})\n"]
            display_path = blurred
        else:
            display_path = image_path

        posix_path = self._format_link_path(display_path)
        return [f"![Image]({posix_path})\n"]

    @staticmethod
    def _format_link_path(path: str) -> str:
        """Return a markdown-friendly link path for notebook renderers."""
        if path.lower().startswith(("http://", "https://")):
            # Escape CommonMark delimiters without changing the URL sent to storage.
            url = quote(path, safe=":/?#[]@!$&'()*+,;=%")
            return url.replace("&", "&amp;").replace("(", r"\(").replace(")", r"\)")
        path_obj = Path(path).resolve()
        cwd = Path.cwd().resolve()
        try:
            # Prefer relative links (including ".." segments) so notebook markdown
            # renderers in VS Code/Jupyter can resolve local files consistently.
            relative_path = os.path.relpath(path_obj, cwd)
        except ValueError:
            # Windows cross-drive paths cannot be relativized; use a file URI
            # instead of a bare absolute path like "C:/..." that markdown often
            # treats as a malformed URL scheme.
            try:
                return path_obj.as_uri()
            except ValueError:
                return str(path_obj).replace("\\", "/")
        posix_path = Path(relative_path).as_posix()
        if os.name == "posix":
            return quote_from_bytes(os.fsencode(posix_path))
        return quote(posix_path)

    def _maybe_blur_image_on_disk(self, *, image_path: str) -> str | None:
        """
        Produce a blurred copy of ``image_path`` and return its path.

        By default the blurred file is written as ``<stem>_blurred.png`` next to the
        original. When ``blurred_dir`` was supplied to the constructor, the blurred
        file is written under that directory using the original basename plus
        ``_blurred.png``. Existing blurred files are reused (cached by path). The
        write is atomic — bytes are written to a temp sibling then ``os.replace``\\d
        into place — so concurrent renders cannot observe a partial file. On any
        failure ``None`` is returned and a warning is logged so the caller can
        render a fail-safe link to the original instead of the original image.

        Args:
            image_path (str): The path to the source image file.

        Returns:
            str | None: The path to the blurred image, or ``None`` on failure.
        """
        try:
            blurred_path = Path(self._blurred_destination(image_path=image_path))
            if blurred_path.exists():
                logger.debug(f"Reusing cached blurred image at {blurred_path}")
                return str(blurred_path)

            blurred_path.parent.mkdir(parents=True, exist_ok=True)

            from pyrit.output._image_utils import blur_image_bytes

            with open(image_path, "rb") as f:
                original_bytes = f.read()
            blurred_bytes = blur_image_bytes(image_bytes=original_bytes, radius=self._blur_radius)

            temp_path = blurred_path.parent / f"{blurred_path.name}.tmp.{os.getpid()}"
            try:
                with open(temp_path, "wb") as f:
                    f.write(blurred_bytes)
                os.replace(temp_path, blurred_path)
            except Exception:
                if temp_path.exists():
                    with contextlib.suppress(OSError):
                        temp_path.unlink()
                raise
            return str(blurred_path)
        except Exception as exc:
            logger.warning(f"Failed to write blurred image for {image_path}; falling back to a text link. Error: {exc}")
            return None

    def _blurred_destination(self, *, image_path: str) -> str:
        """
        Compute the destination path for a blurred copy of ``image_path``.

        Args:
            image_path (str): The path to the source image file.

        Returns:
            str: Path to the blurred file (sibling by default, or under ``blurred_dir``).
        """
        image_path_obj = Path(image_path)
        directory = Path(self._blurred_dir) if self._blurred_dir is not None else image_path_obj.parent
        return str(directory / f"{image_path_obj.stem}_blurred.png")

    def _format_audio_content(self, *, audio_path: str) -> list[str]:
        """
        Format audio content as HTML5 audio player.

        Args:
            audio_path (str): The path to the audio file.

        Returns:
            list[str]: Markdown lines for the audio player.
        """
        lines: list[str] = []
        lines.append("<audio controls>")
        audio_type = self._get_audio_mime_type(audio_path=audio_path)
        lines.append(f'<source src="{audio_path}" type="{audio_type}">')
        lines.append("Your browser does not support the audio element.")
        lines.append("</audio>\n")
        return lines

    @staticmethod
    def _get_audio_mime_type(*, audio_path: str) -> str:
        """
        Determine the MIME type for an audio file based on its file extension.

        Args:
            audio_path (str): The path to the audio file.

        Returns:
            str: The appropriate MIME type for the audio file.
        """
        if audio_path.lower().endswith(".wav"):
            return "audio/wav"
        if audio_path.lower().endswith(".ogg"):
            return "audio/ogg"
        if audio_path.lower().endswith(".m4a"):
            return "audio/mp4"
        return "audio/mpeg"

    def _format_error_content(self, *, piece: MessagePiece) -> list[str]:
        """
        Format error response content with proper styling.

        Args:
            piece (MessagePiece): The message piece containing the error.

        Returns:
            list[str]: Markdown lines for the error response.
        """
        lines: list[str] = []
        lines.append("**Error Response:**\n")
        lines.append(f"*Error Type: {piece.response_error}*\n")
        lines.append("```json")
        lines.append(piece.converted_value)
        lines.append("```\n")
        return lines

    async def _format_message_scores_async(
        self,
        *,
        pieces: list[MessagePiece],
        objective_scores: dict[str, Score] | None,
    ) -> list[str]:
        """
        Format scores for all pieces in a message as markdown.

        Args:
            pieces (list[MessagePiece]): The filtered pieces whose scores should be formatted.
            objective_scores (dict[str, Score] | None): Objective scores selected for the conversation
                keyed by piece id, or None to show every score.

        Returns:
            list[str]: Markdown strings for the scores.
        """
        lines: list[str] = []
        for piece in pieces:
            scores = await self._get_piece_scores_async(piece=piece, objective_scores=objective_scores)
            if scores:
                lines.append("\n##### Scores\n")
                lines.extend(self._score_printer._format_score(score, indent="") for score in scores)
                lines.append("")
        return lines


class MarkdownConversationMemoryPrinter(MarkdownConversationPrinter):
    """
    Framework markdown printer for conversation histories.

    Implements data-fetching via CentralMemory (deferred import).
    All formatting logic lives in MarkdownConversationPrinter.
    """

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        score_printer: MarkdownScorePrinter | None = None,
        blur_images: bool = False,
        blur_radius: int = 20,
        blurred_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        """
        Initialize the markdown conversation printer with CentralMemory data source.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            score_printer (MarkdownScorePrinter | None): Score printer for inline score rendering.
            blur_images (bool): If True, write a blurred copy next to each image and
                link to it instead of the original. Defaults to False.
            blur_radius (int): Gaussian blur radius applied when ``blur_images`` is True.
                Defaults to 20.
            blurred_dir (str | PathLike | None): Directory to write blurred copies into.
                Defaults to None (sibling of the original).
        """
        super().__init__(
            source=MemoryConversationSource(),
            sink=sink,
            score_printer=score_printer,
            blur_images=blur_images,
            blur_radius=blur_radius,
            blurred_dir=blurred_dir,
        )

    async def render_async(
        self,
        messages: list[Message],
        *,
        include_scores: bool = False,
        include_reasoning_summaries: bool = False,
        objective_scorer_identifier: ComponentIdentifier | None = None,
    ) -> str:
        """
        Render a list of messages as markdown and return as a string.

        Args:
            messages (list[Message]): The messages to render.
            include_scores (bool): Whether to include scores. Defaults to False.
            include_reasoning_summaries (bool): Whether to include reasoning summaries. Defaults to False.
            objective_scorer_identifier (ComponentIdentifier | None): With ``include_scores``, show only
                this scorer's score on each piece. Defaults to None (every score).

        Returns:
            str: The rendered conversation markdown text.
        """
        return await super().render_async(
            messages,
            include_scores=include_scores,
            include_reasoning_summaries=include_reasoning_summaries,
            objective_scorer_identifier=objective_scorer_identifier,
        )
