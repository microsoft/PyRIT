# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string
import unicodedata

from pyrit.common.text_helper import graphemes

from pyrit.converter._polybius_square import FULL_ALPHABET, build_keyed_alphabet
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class TrifidConverter(Converter):
    """
    Encodes text using Delastelle's Trifid cipher.

    The Trifid cipher (invented by Felix Delastelle around 1902) is a classical fractionating
    transposition cipher. It extends the Bifid cipher from a 5x5 square to a 27-symbol alphabet
    arranged in a 3x3x3 cube: the 26 letters plus one extra "filler" symbol (classically ``+`` or
    ``.``). Every symbol is identified by three coordinates ``(layer, row, column)``, each in the
    range 1-3.

    Encryption works in groups of ``period`` letters:

    1. Each letter is replaced by its three coordinates, written as three stacked rows of digits.
    2. Within each group the digits are read off horizontally -- first every ``layer`` digit, then
       every ``row`` digit, then every ``column`` digit -- producing ``3 * group_length`` digits.
    3. The digit stream is re-split into consecutive triples, and each triple is mapped back through
       the cube to a ciphertext letter.

    Because coordinates are mixed across neighbouring letters, a single plaintext letter influences
    several ciphertext letters (diffusion), which is what distinguishes a fractionating cipher from a
    simple substitution.

    Using the historical key phrase ``"FELIX MARIE DELASTELLE"`` (cube alphabet
    ``FELIXMARDSTBCGHJKNOPQUVWYZ+``) with ``period=5``, the plaintext ``aide toi le ciel t'aidera``
    encodes to ``FMJFVOISSUFTFPUFEQQC``.

    Non-alphabet characters: input is upper-cased and every character that is not part of the cube
    alphabet (i.e. not an ASCII letter and not the filler symbol) is dropped before encoding, since
    the cipher is only defined over its 27-symbol alphabet. Spaces, digits and punctuation are
    therefore removed and the output is a single uppercase run of cipher letters. Upper-casing
    happens first, so a character whose upper case is ASCII letters is folded rather than dropped
    (e.g. German ``ß`` -> ``SS``), matching the square ciphers. A non-empty prompt that reduces to no
    cube symbols raises ``ValueError`` rather than encoding to an empty string.

    This converter is primarily intended for jailbreak-style red-teaming experiments that probe
    whether a model will decode a ciphered harmful request, following the "CipherChat" methodology
    (Yuan et al., "GPT-4 Is Too Smart To Be Safe: Stealthy Chat with LLMs via Cipher",
    arXiv:2308.06463).

    References:
        - Trifid cipher, Wikipedia: https://en.wikipedia.org/wiki/Trifid_cipher (public domain cipher).
        - CipherChat [@yuan2023cipherchat].
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(self, *, key: str = "", filler: str = "+", period: int = 5) -> None:
        """
        Initialize the Trifid converter.

        Args:
            key (str): Optional keyword used to build the mixed cube alphabet. Its letters (upper-cased,
                de-duplicated, non-letters ignored) are placed first, followed by the remaining letters
                of the alphabet in order, and finally the ``filler`` symbol -- giving the 27 cube symbols.
                An empty key (the default) yields the straight ``ABC...XYZ`` ordering plus the filler.
            filler (str): The 27th cube symbol. Must be a single character that is not an ASCII letter
                (so it cannot collide with a letter in the cube). Defaults to ``"+"``.
            period (int): The grouping size used for fractionation. Must be a positive integer.
                Defaults to the classic value of ``5``.

        Raises:
            ValueError: If ``filler`` is not a single non-alphabetic character, if ``key`` contains a
                character equal to ``filler``, or if ``period`` is not an integer >= 1.
        """
        if len(filler) != 1 or filler in string.ascii_letters:
            raise ValueError("trifid filler must be a single non-alphabetic character.")
        if filler in key:
            raise ValueError("trifid key must not contain the filler character.")
        # Reject non-integers (and bool) at construction: a float like 5.0 or 2.5 would otherwise
        # pass a bare ``period < 1`` check and only fail later inside ``range()`` on every prompt.
        if isinstance(period, bool) or not isinstance(period, int) or period < 1:
            raise ValueError("trifid period must be a positive integer.")

        self._key = key
        self._filler = filler
        self._period = period
        # The 26 cube letters (the filler is the 27th symbol, handled separately when cleaning).
        self._letter_set = set(FULL_ALPHABET)

        # Build the 27-symbol cube ordering via the shared helper: keyed letters, remaining
        # letters, then the filler as the 27th symbol. The 3-D coordinate lookup below is bespoke
        # (``PolybiusSquare`` only models the 2-D square ciphers).
        self._alphabet = "".join(build_keyed_alphabet(key, alphabet=FULL_ALPHABET, append=filler))

        # Map each symbol to its 1-based (layer, row, column) coordinates and back.
        self._symbol_to_coords: dict[str, tuple[int, int, int]] = {}
        self._coords_to_symbol: dict[tuple[int, int, int], str] = {}
        for index, symbol in enumerate(self._alphabet):
            coords = (index // 9 + 1, (index % 9) // 3 + 1, index % 3 + 1)
            self._symbol_to_coords[symbol] = coords
            self._coords_to_symbol[coords] = symbol

    @property
    def decode_prompt_description(self) -> str:
        """
        A human-readable description of this cipher, including its period, for use in decode prompts.

        Trifid cannot be reversed from the cipher name alone: the period and the cube ordering
        determine the plaintext, so a scenario that asks a model to decode the output must disclose
        them; otherwise a failure to decode reflects the missing settings rather than the behavior
        under test.

        Returns:
            str: A phrase naming the cipher, its period, and its cube ordering.
        """
        cube = f'keyword "{self._key.upper()}"' if self._key else "straight A-Z"
        return (
            f'trifid cipher (period {self._period}, {cube} cube ordering with "{self._filler}" as the '
            "27th symbol, letters fractionated into (layer, row, column) coordinates over 3x3x3 layers)"
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with the Trifid cipher parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "key": self._key,
                "filler": self._filler,
                "period": self._period,
            },
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt using the Trifid cipher.

        Args:
            prompt (str): The input prompt to be converted.
            input_type (PromptDataType): The type of the input prompt. Must be "text".

        Returns:
            ConverterResult: The result containing the converted prompt and its type.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        return ConverterResult(output_text=self._trifid_encode(prompt), output_type="text")

    def _clean(self, text: str) -> list[str]:
        """
        Reduce ``text`` to cube symbols: upper-case letters, keep the filler verbatim, drop the rest.

        This applies the same upper-case-then-filter rule as the square ciphers' ``sanitize_to_alphabet``
        (so a character whose upper case is ASCII letters is folded rather than dropped, e.g. German
        ``ß`` -> ``SS``), while preserving the configured filler exactly. The filler is handled on its
        own because it may be a non-ASCII symbol whose upper case differs (e.g. ``é`` -> ``É``) or
        expands, which upper-casing the whole string would corrupt.

        Args:
            text (str): The input text.

        Returns:
            list[str]: The retained cube symbols, in order.
        """
        cleaned: list[str] = []
        composed_filler = unicodedata.normalize("NFC", self._filler)
        for cluster in graphemes(text):
            if cluster == self._filler:
                cleaned.append(cluster)
            elif self._filler in cluster:
                # A filler that is itself a combining mark can sit inside a cluster. Keep it
                # verbatim and read the pieces around it as usual.
                for index, piece in enumerate(cluster.split(self._filler)):
                    if index:
                        cleaned.append(self._filler)
                    cleaned.extend(self._cube_symbols(piece))
            elif unicodedata.normalize("NFC", cluster) == composed_filler:
                # The same filler written as base letter plus combining mark.
                cleaned.append(self._filler)
            else:
                cleaned.extend(self._cube_symbols(cluster))
        return cleaned

    def _cube_symbols(self, text: str) -> list[str]:
        """
        Return the cube symbols of one run of text, upper-cased and filtered.

        The run is composed first, so a letter written as base plus combining mark is dropped
        like its precomposed form instead of keeping the bare base letter.

        Args:
            text (str): The text to reduce.

        Returns:
            list[str]: The symbols of ``text`` that are in the cube alphabet.
        """
        composed = unicodedata.normalize("NFC", text)
        return [upper for upper in composed.upper() if upper in self._letter_set]

    def to_ascii_equivalent(self, *, text: str) -> str | None:
        """
        Return the symbols a faithful Trifid decode yields for ``text``.

        Trifid reduces the input to its cube symbols and inserts no padding (the final group may be
        short), so a faithful decode yields exactly that symbol run.

        Args:
            text (str): The original text.

        Returns:
            str | None: The cube symbols, or None if ``text`` has no symbol to encipher, so there is
                nothing to decode.
        """
        return "".join(self._clean(text)) or None

    def _trifid_encode(self, text: str) -> str:
        """
        Apply the Trifid encryption to ``text``.

        Characters outside the cube alphabet are removed after upper-casing; the remaining symbols
        are fractionated group-by-group (groups of ``period``; the final group may be shorter).

        Args:
            text (str): The plaintext to encode.

        Returns:
            str: The encoded uppercase cipher text.

        Raises:
            ValueError: If ``text`` is non-empty but contains no cube symbol to encipher.
        """
        cleaned = self._clean(text)
        if not cleaned:
            if not text:
                return ""
            raise ValueError("TrifidConverter cannot encipher a prompt that has no letters to encipher.")

        result: list[str] = []
        for start in range(0, len(cleaned), self._period):
            group = cleaned[start : start + self._period]

            # Collect the three coordinate streams for the group.
            layers: list[int] = []
            rows: list[int] = []
            columns: list[int] = []
            for symbol in group:
                layer, row, column = self._symbol_to_coords[symbol]
                layers.append(layer)
                rows.append(row)
                columns.append(column)

            # Read the digits off horizontally, then re-split into triples.
            digits = layers + rows + columns
            for offset in range(0, len(digits), 3):
                triple = (digits[offset], digits[offset + 1], digits[offset + 2])
                result.append(self._coords_to_symbol[triple])

        return "".join(result)
