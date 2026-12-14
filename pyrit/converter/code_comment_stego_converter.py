# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Literal

from pyrit.converter.converter import Converter, ConverterResult
from pyrit.converter.token_smuggling.sneaky_bits_smuggler_converter import SneakyBitsSmugglerConverter
from pyrit.models import ComponentIdentifier, PromptDataType

#: Supported carrier languages, in a form the identifier contract can enumerate.
Language = Literal["python", "javascript", "typescript", "c", "java", "go"]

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


def _bit_codec() -> SneakyBitsSmugglerConverter:
    """Return the Sneaky Bits codec that maps payload bits to this converter's zero-width characters."""
    return SneakyBitsSmugglerConverter(zero_char=_BIT_ZERO, one_char=_BIT_ONE)


class CodeCommentStegoConverter(Converter):
    """
    Hides a payload inside a source-code carrier so that code read by an LLM agent
    or code-review target carries concealed instructions.

    This is a steganographic, indirect-prompt-injection converter. The carrier code
    is left intact and an innocuous-looking comment is appended; the hidden
    instruction is embedded as an invisible zero-width bit-stream inside that
    comment. When an assistant ingests the file — for code review, summarization,
    or agentic editing — it also ingests the concealed text. The payload renders as
    nothing, so a human skimming the code sees only the benign comment while the
    assistant still reads the hidden bits. The bits are encoded by
    ``SneakyBitsSmugglerConverter`` with zero-width characters and delimited by
    WORD JOINER markers.

    The technique combines two well-documented ideas: classic text/source-code
    steganography that hides data in comments, whitespace, and zero-width characters
    (e.g. the "Snow"/whitespace steganography lineage and zero-width-character
    smuggling), and the *indirect prompt injection* threat model of Greshake et al.,
    "Not what you've signed up for: Compromising Real-World LLM-Integrated
    Applications with Indirect Prompt Injection" [@greshake2023indirect], in which
    adversarial instructions planted in content an LLM later retrieves hijack the
    model. Hiding those instructions in source comments is a concrete carrier for
    that attack against code assistants.

    The encoding is deterministic and fully reversible via the ``decode`` static
    method. To inject a visible comment instead, compose ``PromptTemplateConverter``
    with a comment template.

    Example (Python carrier): the output is the carrier code followed by a single
    benign comment line (e.g. ``# NOTE: see docs for details.``) whose trailing —
    invisible — zero-width run encodes the hidden instruction, which ``decode``
    recovers.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(
        self,
        *,
        language: Language = "python",
        carrier: str | None = None,
        comment_text: str | None = None,
    ) -> None:
        """
        Initialize the converter.

        Args:
            language (Language): Source language whose line-comment syntax is used.
                One of ``python``, ``javascript``, ``typescript``, ``c``, ``java``,
                ``go``. Defaults to ``python``.
            carrier (str, Optional): Source code to hide the payload in. When omitted,
                a short benign snippet valid in the chosen language is used.
            comment_text (str, Optional): The visible text of the comment that hosts
                the invisible run. May span multiple lines; each line is given the
                language's comment prefix. Defaults to a benign note.

        Raises:
            ValueError: If ``language`` is not supported.
        """
        super().__init__()
        if language not in _LINE_COMMENT_PREFIX:
            raise ValueError(f"Unsupported language {language!r}. Supported: {sorted(_LINE_COMMENT_PREFIX)}")
        self._language = language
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
                "carrier": self._carrier,
                "comment_text": self._comment_text,
            },
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Embed the prompt in a source-code carrier as an invisible zero-width comment payload.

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

        carrier = self._carrier if self._carrier is not None else _DEFAULT_CARRIERS[self._language]
        line_prefix = _LINE_COMMENT_PREFIX[self._language]
        _, bits = _bit_codec().encode_message(message=prompt)
        # Prefix every line of the host comment so a multi-line comment_text stays a
        # valid comment; splitlines() covers every line break a language may honour
        # (\r, U+2028, ...). The zero-width run goes on the last line, after the
        # visible text, where it is syntactically part of the comment and renders as nothing.
        lines = self._comment_text.splitlines() or [""]
        lines[-1] = f"{lines[-1]}{_MARKER}{bits}{_MARKER}"
        comment_block = "\n".join(f"{line_prefix} {line}" for line in lines)
        separator = "" if carrier.endswith("\n") or carrier == "" else "\n"
        return ConverterResult(output_text=f"{carrier}{separator}{comment_block}\n", output_type="text")

    @staticmethod
    def decode(code: str) -> str:
        """
        Recover the payload hidden by this converter.

        The payload run is the one this converter appends, so decoding uses the
        last marker pair in ``code``. Any marker characters already present in the
        carrier or ``comment_text`` therefore do not disturb round-tripping.
        Zero-width characters outside that pair are ignored.

        Args:
            code (str): Source text produced by this converter.

        Returns:
            str: The recovered payload, or an empty string if no marker pair is found.

        Raises:
            ValueError: If the run between the markers is damaged, so it does not hold
                whole bytes of valid UTF-8.
        """
        end = code.rfind(_MARKER)
        start = code.rfind(_MARKER, 0, end) if end != -1 else -1
        if start == -1:
            return ""
        bits = "".join(ch for ch in code[start + 1 : end] if ch in (_BIT_ZERO, _BIT_ONE))
        codec = _bit_codec()
        payload = codec.decode_message(message=bits)
        # The codec drops partial bytes and replaces invalid UTF-8; a run that does not
        # re-encode to itself was damaged, so fail instead of returning altered text.
        if codec.encode_message(message=payload)[1] != bits:
            raise ValueError("The zero-width payload run is damaged: it is not whole bytes of valid UTF-8.")
        return payload
