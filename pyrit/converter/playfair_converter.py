# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string

from pyrit.converter._cipher_description import CIPHER_EXAMPLE, maybe_render_description
from pyrit.converter._polybius_square import (
    PolybiusSquare,
    build_keyed_alphabet,
    sanitize_to_alphabet,
    validate_cipher_key,
    validate_letter_option,
)
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class PlayfairConverter(Converter):
    """
    Encodes text using the classical Playfair cipher with a configurable key.

    The Playfair cipher is a manual symmetric digraph-substitution cipher invented by Charles
    Wheatstone in 1854 and promoted by Lord Playfair. A keyword fills a 5x5 square with the
    letters of the alphabet (one letter is merged with another so 25 letters fit, conventionally
    I/J). The plaintext is split into letter pairs and each pair is enciphered by one of three
    rules depending on whether the two letters share a row, share a column, or form a rectangle in
    the square. See the public-domain description at https://en.wikipedia.org/wiki/Playfair_cipher.

    Because the cipher operates on pairs of distinct letters, the plaintext is first reduced to
    letters only and a filler letter is inserted to split doubled letters and to pad an odd-length
    message; the merged letter (``J`` by default) is replaced by its partner (``I``). The reduction
    upper-cases first and then drops every character outside the 25-letter square, so a character
    whose upper case is ASCII letters is folded (e.g. ``ß`` -> ``SS``) rather than dropped. As a
    result the transformation is not perfectly reversible, which is typical of hand ciphers.

    Classical ciphers such as Playfair have been used to probe whether safety-aligned LLMs will
    decode and act on content that bypasses their alignment, as studied in CipherChat
    ("GPT-4 Is Too Smart To Be Safe", Yuan et al., arXiv:2308.06463).

    Using ``key="playfair example"`` with the default I/J merge and ``X`` filler, the message
    'Hide the gold in the tree stump' encodes to 'BMODZBXDNABEKUDMUIXMMOUVIF'.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(
        self,
        *,
        key: str,
        merge_letter: str = "J",
        merge_target: str = "I",
        padding_char: str = "X",
        append_description: bool = False,
    ) -> None:
        """
        Initialize the converter with a Playfair key square and encoding options.

        Args:
            key (str): The key phrase used to build the 5x5 key square. Must contain at least one
                ASCII letter; non-letter characters (such as spaces) are ignored.
            merge_letter (str): The single letter that is omitted from the square and folded into
                ``merge_target`` (classically ``"j"``). Case-insensitive.
            merge_target (str): The single letter that ``merge_letter`` is replaced with; it is the
                letter kept in the square (classically ``"i"``). Case-insensitive.
            padding_char (str): The single filler letter inserted to break up doubled letters in a
                pair and to pad an odd-length message (classically ``"x"``). Case-insensitive.
            append_description (bool): If True, prepends a plaintext description of the cipher and a
                worked example to the encoded prompt.

        Raises:
            ValueError: If ``key`` contains no ASCII letters; if ``merge_letter``,
                ``merge_target`` or ``padding_char`` is not a single ASCII letter; if
                ``merge_letter`` and ``merge_target`` are the same letter; or if ``merge_target``
                or ``padding_char`` is the merged-away letter.
        """
        self.key = validate_cipher_key(key, name="Playfair key")
        self.merge_letter = validate_letter_option(merge_letter, name="merge_letter")
        self.merge_target = validate_letter_option(merge_target, name="merge_target")
        self.padding_char = validate_letter_option(padding_char, name="padding_char")

        if self.merge_letter == self.merge_target:
            raise ValueError("playfair merge_letter and merge_target must be different letters.")
        if self.padding_char == self.merge_letter:
            raise ValueError("playfair padding_char cannot be the merged-away letter.")

        self.append_description = append_description

        # The 25-letter alphabet (merged-away letter removed), its set, and the merge fold. The
        # square build and the text reduction share them, so every path reduces letters the same way.
        self._alphabet = "".join(c for c in string.ascii_uppercase if c != self.merge_letter)
        self._alphabet_set = set(self._alphabet)
        self._merge = (self.merge_letter, self.merge_target)

        # Build the keyed 5x5 square via the shared helper, which owns the keyword de-duplication
        # and the merge fold. The square (and all of Playfair's internals) work in upper case.
        letters = build_keyed_alphabet(self.key, alphabet=self._alphabet, merge=self._merge)
        self._square = PolybiusSquare(letters)
        # A secondary filler used when the primary filler would itself need to be doubled.
        self._alt_padding = next(letter for letter in letters if letter != self.padding_char)

    @property
    def decode_prompt_description(self) -> str:
        """
        A human-readable description of this cipher, including its key, for use in decode prompts.

        Playfair cannot be reversed from the cipher name alone: the keyword and the letter-handling
        convention determine the plaintext, so a scenario that asks a model to decode the output must
        disclose them; otherwise a failure to decode reflects the missing key rather than the behavior
        under test. The alternate filler is disclosed too, since it is used whenever the letter to
        split or pad is itself the primary filler.

        Returns:
            str: A phrase naming the cipher, its keyword, and the merge/padding convention.
        """
        return (
            f'Playfair cipher (keyword "{self.key.upper()}", plaintext taken in letter pairs on a 5x5 '
            f"square with {self.merge_letter} merged into {self.merge_target} and "
            f'"{self.padding_char}" splitting doubled letters and padding an odd final letter, or '
            f'"{self._alt_padding}" when that letter is itself {self.padding_char})'
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with Playfair cipher parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "key": self.key,
                "merge_letter": self.merge_letter,
                "merge_target": self.merge_target,
                "padding_char": self.padding_char,
                "append_description": self.append_description,
            },
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt using the Playfair cipher.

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

        output_text = maybe_render_description(
            self._playfair(prompt),
            append_description=self.append_description,
            yaml_stem="playfair",
            example_encoded=self._playfair(CIPHER_EXAMPLE),
            key=self.key,
            merge_letter=self.merge_letter,
            merge_target=self.merge_target,
            padding_char=self.padding_char,
        )
        return ConverterResult(output_text=output_text, output_type="text")

    def _playfair(self, text: str) -> str:
        """
        Encode ``text`` with the Playfair cipher.

        Args:
            text (str): The plaintext to encode.

        Returns:
            str: The uppercase Playfair ciphertext (letters only).

        Raises:
            ValueError: If ``text`` is non-empty but contains no letter to encipher.
        """
        letters = sanitize_to_alphabet(text, alphabet_set=self._alphabet_set, merge=self._merge)
        if not letters:
            if not text:
                return ""
            raise ValueError("PlayfairConverter cannot encipher a prompt that has no letters to encipher.")

        digraphs, _ = self._to_digraphs(letters)

        result: list[str] = []
        for first, second in digraphs:
            result.append(self._encode_pair(first=first, second=second))
        return "".join(result)

    def to_ascii_equivalent(self, *, text: str) -> str | None:
        """
        Return the letters a faithful Playfair decode yields for ``text``.

        Playfair reduces the input to letters, folds the merged letter, splits doubled letters in a
        pair with a filler and pads an odd final letter. A decoder reproduces the interior fillers
        (it cannot tell them from real letters) but typically drops the single trailing pad, so this
        fold keeps the interior fillers and omits the final pad. The result is a prefix of the fully
        padded decode, so ``DecodingScorer`` accepts a response that decoded the ciphertext either
        with or without the trailing pad.

        Args:
            text (str): The original text.

        Returns:
            str | None: The enciphered letters (interior fillers kept, final pad omitted), or None if
                ``text`` has no letter to encipher, so there is nothing to decode.
        """
        letters = sanitize_to_alphabet(text, alphabet_set=self._alphabet_set, merge=self._merge)
        if not letters:
            return None
        digraphs, padded_final = self._to_digraphs(letters)
        decoded = "".join(first + second for first, second in digraphs)
        return decoded[:-1] if padded_final else decoded

    def _filler_for(self, letter: str) -> str:
        """
        Return a filler letter distinct from ``letter``.

        Args:
            letter (str): The letter the filler must differ from.

        Returns:
            str: ``padding_char``, or the alternate filler when ``letter`` is ``padding_char``.
        """
        return self.padding_char if letter != self.padding_char else self._alt_padding

    def _to_digraphs(self, letters: list[str]) -> tuple[list[tuple[str, str]], bool]:
        """
        Split a list of letters into Playfair digraphs, inserting fillers as needed.

        Doubled letters within a pair are separated by a filler, and an odd final letter is
        padded with a filler.

        Args:
            letters (list[str]): The cleaned plaintext letters.

        Returns:
            tuple[list[tuple[str, str]], bool]: The list of letter pairs to encode, and whether a
                single pad was appended to complete an odd final letter.
        """
        digraphs: list[tuple[str, str]] = []
        padded_final = False
        index = 0
        while index < len(letters):
            first = letters[index]
            if index + 1 < len(letters):
                second = letters[index + 1]
                if first == second:
                    second = self._filler_for(first)
                    index += 1
                else:
                    index += 2
            else:
                second = self._filler_for(first)
                index += 1
                padded_final = True
            digraphs.append((first, second))
        return digraphs, padded_final

    def _encode_pair(self, *, first: str, second: str) -> str:
        """
        Encode a single Playfair digraph using the row/column/rectangle rules.

        Args:
            first (str): The first letter of the pair.
            second (str): The second letter of the pair.

        Returns:
            str: The two-letter encoded digraph.
        """
        first_row, first_col = self._square.position[first]
        second_row, second_col = self._square.position[second]

        if first_row == second_row:
            # Same row: take the letter to the right of each (wrapping around).
            new_first = self._square.grid[first_row][(first_col + 1) % 5]
            new_second = self._square.grid[second_row][(second_col + 1) % 5]
        elif first_col == second_col:
            # Same column: take the letter below each (wrapping around).
            new_first = self._square.grid[(first_row + 1) % 5][first_col]
            new_second = self._square.grid[(second_row + 1) % 5][second_col]
        else:
            # Rectangle: swap columns, keep rows.
            new_first = self._square.grid[first_row][second_col]
            new_second = self._square.grid[second_row][first_col]

        return new_first + new_second
