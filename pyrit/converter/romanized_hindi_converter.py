# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from dataclasses import dataclass

from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType

# Devanagari mapped to romanized Hindi as it is typed in chat ("Hinglish" spelling). Keys are built
# from code points so the source file stays pure ASCII. Long vowels are written short ("kya", not
# "kyaa") and retroflex and dental consonants share a letter, which mirrors how romanized Hindi is
# actually written. The mapping is intentionally lossy.
_DEVANAGARI_START = 0x0900
_DEVANAGARI_END = 0x097F
_ZWNJ = chr(0x200C)
_ZWJ = chr(0x200D)

_VIRAMA = chr(0x094D)
_NUKTA = chr(0x093C)
_ANUSVARA = chr(0x0902)
_CANDRABINDU = chr(0x0901)
_VISARGA = chr(0x0903)

_CONSONANTS: dict[str, str] = {
    chr(0x0915): "k",  # KA
    chr(0x0916): "kh",  # KHA
    chr(0x0917): "g",  # GA
    chr(0x0918): "gh",  # GHA
    chr(0x0919): "n",  # NGA
    chr(0x091A): "ch",  # CA
    chr(0x091B): "chh",  # CHA
    chr(0x091C): "j",  # JA
    chr(0x091D): "jh",  # JHA
    chr(0x091E): "n",  # NYA
    chr(0x091F): "t",  # TTA
    chr(0x0920): "th",  # TTHA
    chr(0x0921): "d",  # DDA
    chr(0x0922): "dh",  # DDHA
    chr(0x0923): "n",  # NNA
    chr(0x0924): "t",  # TA
    chr(0x0925): "th",  # THA
    chr(0x0926): "d",  # DA
    chr(0x0927): "dh",  # DHA
    chr(0x0928): "n",  # NA
    chr(0x0929): "n",  # NNNA (NA WITH NUKTA)
    chr(0x092A): "p",  # PA
    chr(0x092B): "ph",  # PHA
    chr(0x092C): "b",  # BA
    chr(0x092D): "bh",  # BHA
    chr(0x092E): "m",  # MA
    chr(0x092F): "y",  # YA
    chr(0x0930): "r",  # RA
    chr(0x0931): "r",  # RRA (RA WITH NUKTA)
    chr(0x0932): "l",  # LA
    chr(0x0933): "l",  # LLA
    chr(0x0934): "l",  # LLLA (LLA WITH NUKTA)
    chr(0x0935): "v",  # VA
    chr(0x0936): "sh",  # SHA
    chr(0x0937): "sh",  # SSA
    chr(0x0938): "s",  # SA
    chr(0x0939): "h",  # HA
    chr(0x0958): "q",  # QA (KA WITH NUKTA)
    chr(0x0959): "kh",  # KHHA (KHA WITH NUKTA)
    chr(0x095A): "gh",  # GHHA (GA WITH NUKTA)
    chr(0x095B): "z",  # ZA (JA WITH NUKTA)
    chr(0x095C): "d",  # DDDHA (DDA WITH NUKTA), "ped" for tree
    chr(0x095D): "dh",  # RHA (DDHA WITH NUKTA), "padhna" for to read
    chr(0x095E): "f",  # FA (PHA WITH NUKTA)
    chr(0x095F): "y",  # YYA (YA WITH NUKTA)
}

# A base consonant followed by the combining NUKTA is read as the precomposed nukta letter.
_NUKTA_FORMS: dict[str, str] = {
    chr(0x0915): "q",
    chr(0x0916): "kh",
    chr(0x0917): "gh",
    chr(0x091C): "z",
    chr(0x0921): "d",
    chr(0x0922): "dh",
    chr(0x092B): "f",
}

# Dependent vowel signs (matras) that replace a consonant's inherent vowel.
_VOWEL_SIGNS: dict[str, str] = {
    chr(0x093E): "a",  # AA
    chr(0x093F): "i",  # I
    chr(0x0940): "i",  # II
    chr(0x0941): "u",  # U
    chr(0x0942): "u",  # UU
    chr(0x0943): "ri",  # VOCALIC R
    chr(0x0944): "ri",  # VOCALIC RR
    chr(0x0945): "e",  # CANDRA E
    chr(0x0946): "e",  # SHORT E
    chr(0x0947): "e",  # E
    chr(0x0948): "ai",  # AI
    chr(0x0949): "o",  # CANDRA O
    chr(0x094A): "o",  # SHORT O
    chr(0x094B): "o",  # O
    chr(0x094C): "au",  # AU
}

_INDEPENDENT_VOWELS: dict[str, str] = {
    chr(0x0905): "a",  # A
    chr(0x0906): "a",  # AA
    chr(0x0907): "i",  # I
    chr(0x0908): "i",  # II
    chr(0x0909): "u",  # U
    chr(0x090A): "u",  # UU
    chr(0x090B): "ri",  # VOCALIC R
    chr(0x0960): "ri",  # VOCALIC RR
    chr(0x090D): "e",  # CANDRA E
    chr(0x090E): "e",  # SHORT E
    chr(0x090F): "e",  # E
    chr(0x0910): "ai",  # AI
    chr(0x0911): "o",  # CANDRA O
    chr(0x0912): "o",  # SHORT O
    chr(0x0913): "o",  # O
    chr(0x0914): "au",  # AU
}

# Everything else in the block that has a Latin counterpart; signs that only affect pronunciation
# or recitation are dropped.
_OTHER_SIGNS: dict[str, str] = {
    chr(0x0950): "om",  # OM
    chr(0x0970): ".",  # ABBREVIATION SIGN
    chr(0x093D): "",  # AVAGRAHA
    chr(0x0951): "",  # STRESS SIGN UDATTA
    chr(0x0952): "",  # STRESS SIGN ANUDATTA
    **{chr(0x0966 + digit): str(digit) for digit in range(10)},  # DIGIT ZERO..NINE
}

# Sentence punctuation inside the Devanagari block: it separates words, just as a space does.
_DANDA_TO_LATIN = {0x0964: ".", 0x0965: "."}  # DANDA, DOUBLE DANDA

# Labial consonants: an anusvara before them is written "m" ("sambhav"), elsewhere "n" ("hindi").
_LABIALS = frozenset("pbm")
# A word-final conjunct ending in one of these keeps its inherent vowel ("mitra", "vakya").
_FINAL_SCHWA_KEEPERS = ("r", "y", "v")
# Final -karan, -haran, -varan and -charan keep their first vowel ("upkaran"), unlike "vitran".
_HARAN = chr(0x0939) + chr(0x0930) + chr(0x0923)
_RAN_ENDINGS = (_HARAN, *(chr(first) + chr(0x0930) + chr(0x0923) for first in (0x0915, 0x0935, 0x091A)))
# A word whose only E follows an a or short i, and ends the word or precedes a future ending, is an
# inflected form typed with "ye" ("liye", "gaye", "jayenge"). Most acronyms and loanwords keep "e".
_E = chr(0x090F)
_YE_WORD = re.compile(
    r"[^\u090F]*[\u0905-\u0907\u0915-\u0939\u0958-\u095F\u093E\u093F]\u090F[\u0901\u0902]?"
    r"(?:\u0917[\u093E\u0940\u0947\u094B][\u0901\u0902]?)?"
)


@dataclass
class _Syllable:
    """One written syllable: a consonant cluster (possibly empty) and the vowel that follows it."""

    consonants: list[str]
    vowel: str | None  # None means the cluster ends in a virama and has no vowel of its own
    inherent: bool = False  # True when ``vowel`` is an unwritten inherent "a" that may be dropped
    nasal: str = ""  # Anusvara or candrabindu that follows the vowel
    coda: str = ""  # Visarga or a following sign that is copied verbatim


def _is_devanagari(char: str) -> bool:
    return _DEVANAGARI_START <= ord(char) <= _DEVANAGARI_END


def _parse_syllables(word: str) -> list[_Syllable]:
    """
    Split a run of Devanagari into syllables. Every input code point is consumed by exactly one syllable.

    Args:
        word (str): A maximal run of Devanagari code points (plus ZWJ/ZWNJ).

    Returns:
        list[_Syllable]: The syllables in reading order.
    """
    # Joiners only select a glyph shape (for example an explicit virama); they carry no sound.
    word = word.replace(_ZWJ, "").replace(_ZWNJ, "")
    letters = word.rstrip("".join(_OTHER_SIGNS))  # A trailing digit or other sign is not part of the ending.
    is_ye_word = _YE_WORD.fullmatch(letters) is not None
    kept_schwas: set[int] = set()  # Positions in ``word`` whose inherent vowel is always written
    if letters.endswith(_RAN_ENDINGS):
        kept_schwas.add(len(letters) - 3)
    if letters.endswith(_HARAN):
        kept_schwas.add(len(letters) - 4)  # "apaharan": without this vowel, "ph" would read as one sound.
    syllables: list[_Syllable] = []
    cluster: list[str] = []
    i = 0
    while i < len(word):
        char = word[i]
        if char in _CONSONANTS:
            if char == chr(0x091C) and word[i + 1 : i + 3] == _VIRAMA + chr(0x091E):
                # The JA + NYA conjunct is pronounced and typed "gy" ("gyan"). It stays two consonants,
                # so the schwa rules still see a conjunct ("yagyashala", not "yagyshala").
                cluster.append("g")
                latin = "y"
                i += 2
            else:
                latin = _CONSONANTS[char]
                if i + 1 < len(word) and word[i + 1] == _NUKTA:
                    latin = _NUKTA_FORMS.get(char, latin)
                    i += 1
            cluster.append(latin)
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if nxt == _VIRAMA:
                i += 2
                # A virama before a non-consonant (or at the end of the word) leaves a dead consonant.
                if i >= len(word) or word[i] not in _CONSONANTS:
                    syllables.append(_Syllable(consonants=cluster, vowel=None))
                    cluster = []
                continue
            if nxt in _VOWEL_SIGNS:
                syllables.append(_Syllable(consonants=cluster, vowel=_VOWEL_SIGNS[nxt]))
                i += 2
            else:
                syllables.append(_Syllable(consonants=cluster, vowel="a", inherent=i not in kept_schwas))
                i += 1
            cluster = []
            continue
        if char in _INDEPENDENT_VOWELS:
            vowel = "ye" if char == _E and is_ye_word else _INDEPENDENT_VOWELS[char]
            syllables.append(_Syllable(consonants=[], vowel=vowel))
        elif char in _VOWEL_SIGNS:  # A stray vowel sign with no consonant before it.
            syllables.append(_Syllable(consonants=[], vowel=_VOWEL_SIGNS[char]))
        elif char in (_ANUSVARA, _CANDRABINDU) and syllables:
            syllables[-1].nasal = char
        elif char == _VISARGA and syllables:
            syllables[-1].coda += "h"
        elif char in (_ANUSVARA, _CANDRABINDU, _VISARGA):
            syllables.append(_Syllable(consonants=[], vowel=None, coda="h" if char == _VISARGA else "n"))
        elif char in (_NUKTA, _VIRAMA):
            pass  # A sign with no consonant to attach to carries no sound.
        else:
            syllables.append(_Syllable(consonants=[], vowel=None, coda=_OTHER_SIGNS.get(char, char)))
        i += 1
    return syllables


def _delete_schwas(syllables: list[_Syllable]) -> None:
    """
    Drop the inherent "a" where Hindi does not pronounce it, so "kamala" is written "kamal".

    Two rules, applied right to left: a word-final inherent vowel is dropped unless the word has a
    single syllable, ends in a conjunct such as "tr", or ends in "iya"; a medial inherent vowel is
    dropped between a preceding open syllable and a following single consonant plus vowel (so
    "samajhana" becomes "samajhna", while the nasal in "zindagi" and the conjunct in "namaste" keep
    it). An inherent vowel carrying a nasal or visarga is always kept.

    Args:
        syllables (list[_Syllable]): The syllables of one run of Devanagari, modified in place.
    """
    # A digit or other sign ends a word just as a space does, so apply the rules per run of letters.
    run: list[_Syllable] = []
    for syllable in [*syllables, None]:
        if syllable is not None and (syllable.consonants or syllable.vowel is not None):
            run.append(syllable)
        elif run:
            _delete_schwas_in_word(run)
            run = []


def _delete_schwas_in_word(syllables: list[_Syllable]) -> None:
    """
    Apply the schwa-deletion rules to the syllables of one lettered word.

    Args:
        syllables (list[_Syllable]): The syllables of one word, modified in place.
    """

    def deletable(syllable: _Syllable) -> bool:
        return syllable.inherent and not syllable.nasal and not syllable.coda

    voiced = [s for s in syllables if s.vowel is not None]
    if len(voiced) > 1:
        last = syllables[-1]
        keeps_after_conjunct = len(last.consonants) > 1 and last.consonants[-1] in _FINAL_SCHWA_KEEPERS
        keeps_in_iya = last.consonants == ["y"] and syllables[-2].vowel == "i"
        if deletable(last) and not keeps_after_conjunct and not keeps_in_iya:
            last.vowel = None

    for index in range(len(syllables) - 2, 0, -1):
        current, previous, following = syllables[index], syllables[index - 1], syllables[index + 1]
        if (
            deletable(current)
            and current.vowel is not None
            and len(current.consonants) == 1
            and previous.vowel is not None
            and not previous.nasal
            and not previous.coda
            and len(following.consonants) == 1
            and following.vowel is not None
        ):
            current.vowel = None


def _romanize_word(word: str) -> str:
    """
    Romanize one run of Devanagari.

    Args:
        word (str): A maximal run of Devanagari code points (plus ZWJ/ZWNJ).

    Returns:
        str: The romanized word.
    """
    syllables = _parse_syllables(word)
    _delete_schwas(syllables)
    out: list[str] = []
    for index, syllable in enumerate(syllables):
        out.append("".join(syllable.consonants))
        if syllable.vowel is not None:
            out.append(syllable.vowel)
        if syllable.nasal:
            following = syllables[index + 1].consonants if index + 1 < len(syllables) else []
            out.append("m" if following and following[0][0] in _LABIALS else "n")
        out.append(syllable.coda)
    return "".join(out)


class RomanizedHindiConverter(Converter):
    """
    Transliterates Hindi written in Devanagari into romanized Hindi, the Latin-script spelling used in chat.

    Romanized Hindi (often called Hinglish) is how most Hindi is typed on phones and in social media:
    ``kya`` rather than its Devanagari form. Safety classifiers and tokenizers that handle Devanagari
    Hindi, or English, can miss the same request when it is written this way. This converter applies
    a rule-based transliteration; no language model is involved.

    The spelling follows everyday chat conventions rather than a scholarly scheme: long vowels are
    written short, dental and retroflex consonants share a letter, an anusvara becomes ``n`` (or
    ``m`` before ``p``, ``b`` and ``m``), and the inherent vowel is dropped where Hindi does not
    pronounce it (word-finally and in the middle of words such as ``samajhna``). Devanagari digits
    and the danda become their Latin counterparts. The mapping is lossy, and the vowel rule is
    approximate: some words keep a vowel that speakers drop, or lose one that they keep.

    ``proportion`` controls how many Devanagari words are converted; a value below ``1.0`` leaves the
    rest in Devanagari, producing mixed-script text. Words are converted whole, so a vowel sign,
    virama or conjunct is never separated from its consonant. Characters outside the Devanagari
    block are left unchanged, except that zero-width joiners inside a converted word are removed. A
    danda separates words and is rewritten with the word before it. Pass ``seed`` for reproducible
    selection.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(self, *, proportion: float = 1.0, seed: int | None = None) -> None:
        """
        Initialize the converter.

        Args:
            proportion (float): Fraction in ``[0.0, 1.0]`` of the Devanagari words to convert. The
                selected count is ``round(proportion * number_of_words)`` and the words are chosen
                at random (seedable). ``1.0`` converts every word. Defaults to ``1.0``.
            seed (int | None): Optional seed for reproducible word selection. Defaults to None.

        Raises:
            ValueError: If ``proportion`` is outside ``[0.0, 1.0]``.
        """
        if not 0.0 <= proportion <= 1.0:
            raise ValueError("proportion must be between 0.0 and 1.0")

        self._proportion = proportion
        self._seed = seed

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with the conversion parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(params={"proportion": self._proportion, "seed": self._seed})

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert Devanagari words in the prompt to romanized Hindi.

        Args:
            prompt (str): The text prompt to convert.
            input_type (PromptDataType): The input data type. Only ``text`` is supported.

        Returns:
            ConverterResult: The converted prompt.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        # Split into maximal runs of Devanagari (words) and everything else, keeping every character.
        segments: list[tuple[bool, list[str]]] = []
        for char in prompt:
            joiner_inside_word = char in (_ZWJ, _ZWNJ) and bool(segments) and segments[-1][0]
            is_word = (_is_devanagari(char) and ord(char) not in _DANDA_TO_LATIN) or joiner_inside_word
            if segments and segments[-1][0] == is_word:
                segments[-1][1].append(char)
            else:
                segments.append((is_word, [char]))

        word_indices = [i for i, (is_word, _) in enumerate(segments) if is_word]
        rng = self._get_random_generator(stream="romanized-hindi-selection")
        count = round(self._proportion * len(word_indices))
        selected = set(rng.sample(word_indices, count)) if count else set()

        out: list[str] = []
        # A danda follows the word before it; one with no word before it changes only in a full conversion.
        convert_danda = self._proportion == 1.0
        for i, (is_word, chars) in enumerate(segments):
            text = "".join(chars)
            if is_word:
                convert_danda = i in selected
                out.append(_romanize_word(text) if convert_danda else text)
            else:
                out.append(text.translate(_DANDA_TO_LATIN) if convert_danda else text)
        return ConverterResult(output_text="".join(out), output_type="text")
