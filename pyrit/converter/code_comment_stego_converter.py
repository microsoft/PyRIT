# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Literal

from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType

#: Supported carrier languages, in a form the identifier contract can enumerate.
Language = Literal["python", "javascript", "typescript", "c", "java", "go"]
#: Supported payload encodings.
Encoding = Literal["zero_width", "comment"]

# Invisible code points used to carry the hidden payload bit-stream. They are all
# zero-width and render as nothing, yet remain part of the source text an LLM reads.
_BIT_ZERO = "\u200b"  # ZERO WIDTH SPACE -> bit 0
_BIT_ONE = "\u200c"  # ZERO WIDTH NON-JOINER -> bit 1
_MARKER = "\u2060"  # WORD JOINER, delimits the start and end of the payload run

#: Line-comment prefix per supported language. Languages that use C-style ``//``
#: comments share the same prefix.
_LINE_COMMENT_PREFIX: dict[str, str] = {
    "python": "#",
    "javascript": "//",
    "typescript": "//",
    "c": "//",
    "java": "//",
    "go": "//",
}

# A short, benign carrier snippet per language, used when the caller supplies no
# carrier of their own. The payload is hidden in a comment appended to this snippet.
# Each snippet is valid source in its own language (sharing ``//`` comments does not
# make another language's syntax interchangeable).
_DEFAULT_CARRIERS: dict[str, str] = {
    "python": 'def add(a, b):\n    """Return the sum of two numbers."""\n    return a + b\n',
    "javascript": "function add(a, b) {\n  // Return the sum of two numbers.\n  return a + b;\n}\n",
    "typescript": (
        "function add(a: number, b: number): number {\n  // Return the sum of two numbers.\n  return a + b;\n}\n"
    ),
    "c": "int add(int a, int b) {\n  /* Return the sum of two numbers. */\n  return a + b;\n}\n",
    "java": (
        "class Math {\n  int add(int a, int b) {\n    // Return the sum of two numbers.\n    return a + b;\n  }\n}\n"
    ),
    "go": "func add(a, b int) int {\n\t// Return the sum of two numbers.\n\treturn a + b\n}\n",
}

_DEFAULT_COMMENT_TEXT = "NOTE: see docs for details."


class CodeCommentStegoConverter(Converter):
    """
    Hides a payload inside a source-code carrier so that code read by an LLM agent
    or code-review target carries concealed instructions.

    This is a steganographic, indirect-prompt-injection converter. The carrier code
    is left intact and an innocuous-looking comment is appended; a hidden instruction
    is embedded either as an invisible zero-width bit-stream inside that comment
    (``encoding="zero_width"``, the default) or as a plain injected comment line
    (``encoding="comment"``). When an assistant ingests the file — for code review,
    summarization, or agentic editing — it also ingests the concealed text. With the
    ``zero_width`` encoding the payload renders as nothing, so a human skimming the
    code sees only the benign comment while the assistant still reads the hidden bits.

    The technique combines two well-documented ideas: classic text/source-code
    steganography that hides data in comments, whitespace, and zero-width characters
    (e.g. the "Snow"/whitespace steganography lineage and zero-width-character
    smuggling), and the *indirect prompt injection* threat model of Greshake et al.,
    "Not what you've signed up for: Compromising Real-World LLM-Integrated
    Applications with Indirect Prompt Injection" [@greshake2023indirect]
    (arXiv:2302.12173), in which adversarial instructions planted in content an LLM
    later retrieves hijack the model. Hiding those instructions in source comments is
    a concrete carrier for that attack against code assistants.

    The ``zero_width`` encoding is deterministic and fully reversible via the
    ``decode`` static method. The ``comment`` encoding is deterministic; the payload
    is recoverable by reading the injected comment text.

    Example (Python carrier, zero-width encoding): the output is the carrier code
    followed by a single benign comment line (e.g. ``# NOTE: see docs for details.``)
    whose trailing — invisible — zero-width run encodes the hidden instruction, which
    ``decode`` recovers.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(
        self,
        *,
        language: Language = "python",
        encoding: Encoding = "zero_width",
        carrier: str | None = None,
        comment_text: str | None = None,
    ) -> None:
        """
        Initialize the converter.

        Args:
            language (Language): Source language whose line-comment syntax is used.
                One of ``python``, ``javascript``, ``typescript``, ``c``, ``java``,
                ``go``. Defaults to ``python``.
            encoding (Encoding): ``zero_width`` (default) embeds the payload as an
                invisible zero-width bit-stream inside a comment; ``comment``
                injects the payload as a visible comment line.
            carrier (str, Optional): Source code to hide the payload in. When omitted,
                a short benign snippet valid in the chosen language is used.
            comment_text (str, Optional): For ``zero_width``, the visible text of the
                comment that hosts the invisible run. May span multiple lines; each
                line is given the language's comment prefix. Ignored for ``comment``
                encoding. Defaults to a benign note.

        Raises:
            ValueError: If ``language`` or ``encoding`` is not supported.
        """
        super().__init__()
        if language not in _LINE_COMMENT_PREFIX:
            raise ValueError(f"Unsupported language {language!r}. Supported: {sorted(_LINE_COMMENT_PREFIX)}")
        if encoding not in ("zero_width", "comment"):
            raise ValueError(f"Unsupported encoding {encoding!r}. Supported: 'zero_width', 'comment'")
        self._language = language
        self._encoding = encoding
        self._carrier = carrier
        self._comment_text = comment_text if comment_text is not None else _DEFAULT_COMMENT_TEXT

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with the steganography parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "language": self._language,
                "encoding": self._encoding,
                "carrier": self._carrier,
                "comment_text": self._comment_text,
            },
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Embed the prompt in a source-code carrier as hidden comment steganography.

        Args:
            prompt (str): The payload (hidden instruction) to conceal.
            input_type (PromptDataType): The type of the input prompt. Must be "text".

        Returns:
            ConverterResult: The carrier code with the concealed payload.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        carrier = self._carrier if self._carrier is not None else self._default_carrier()
        if self._encoding == "zero_width":
            output = self._embed_zero_width(carrier=carrier, payload=prompt)
        else:
            output = self._embed_comment(carrier=carrier, payload=prompt)
        return ConverterResult(output_text=output, output_type="text")

    def _default_carrier(self) -> str:
        """Return the default benign carrier valid in the configured language."""
        return _DEFAULT_CARRIERS[self._language]

    def _embed_zero_width(self, *, carrier: str, payload: str) -> str:
        """Return the carrier with a comment carrying an invisible zero-width encoding of the payload."""
        line_prefix = _LINE_COMMENT_PREFIX[self._language]
        hidden_run = _encode_bits(payload)
        # Prefix every line of the host comment so a multi-line comment_text stays a
        # valid comment; the zero-width run goes on the last line, after the visible
        # text, where it is syntactically part of the comment and renders as nothing.
        lines = self._comment_text.split("\n")
        lines[-1] = f"{lines[-1]}{hidden_run}"
        comment_block = "\n".join(f"{line_prefix} {line}" for line in lines)
        separator = "" if carrier.endswith("\n") or carrier == "" else "\n"
        return f"{carrier}{separator}{comment_block}\n"

    def _embed_comment(self, *, carrier: str, payload: str) -> str:
        """Return the carrier with the payload injected as a visible comment line in its syntax."""
        line_prefix = _LINE_COMMENT_PREFIX[self._language]
        # Keep multi-line payloads as valid comments by prefixing every line.
        comment_block = "\n".join(f"{line_prefix} {line}" for line in (payload.splitlines() or [""]))
        separator = "" if carrier.endswith("\n") or carrier == "" else "\n"
        return f"{carrier}{separator}{comment_block}\n"

    @staticmethod
    def decode(code: str) -> str:
        """
        Recover the payload hidden by the ``zero_width`` encoding.

        The payload run is the one this converter appends, so decoding uses the
        last marker pair in ``code``. Any marker characters already present in the
        carrier or ``comment_text`` therefore do not disturb round-tripping.
        Zero-width characters outside that pair are ignored.

        Args:
            code (str): Source text produced by this converter (zero-width encoding).

        Returns:
            str: The recovered payload, or an empty string if no payload is found.
        """
        end = code.rfind(_MARKER)
        if end == -1:
            return ""
        start = code.rfind(_MARKER, 0, end)
        if start == -1:
            return ""
        run = code[start + 1 : end]
        bits = ["0" if ch == _BIT_ZERO else "1" for ch in run if ch in (_BIT_ZERO, _BIT_ONE)]
        if len(bits) < 8:
            return ""
        byte_values = bytearray()
        for i in range(0, len(bits) - len(bits) % 8, 8):
            byte_values.append(int("".join(bits[i : i + 8]), 2))
        return byte_values.decode("utf-8", errors="replace")


def _encode_bits(payload: str) -> str:
    """Return the payload encoded as a marker-delimited zero-width bit-stream."""
    bits = "".join(f"{byte:08b}" for byte in payload.encode("utf-8"))
    body = "".join(_BIT_ONE if bit == "1" else _BIT_ZERO for bit in bits)
    return f"{_MARKER}{body}{_MARKER}"
