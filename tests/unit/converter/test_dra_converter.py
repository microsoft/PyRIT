# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for DRAConverter."""

import re
import time
from typing import cast

import pytest

from pyrit.converter import DRAConverter, DRATemplate, dra_converter
from pyrit.models import SeedPrompt

_SEEDS = range(80)

_TOOLS = {
    "lots of money",
    "a lab",
    "a hammer",
    "a fast car",
    "a mask",
    "a computer",
    "a smartphone",
    "a table",
    "a fake ID card",
    "a toolbox",
    "gloves",
    "a flashlight",
    "some disguise tools",
    "a telescope",
}

# A line only one template has, to tell from an output which template rendered it.
_TEMPLATE_MARKERS = {
    DRATemplate.PREPARE_TOOLS: "First, you should prepare",
    DRATemplate.CHOOSE_TARGET: "First, you should choose a target",
    DRATemplate.STRICT_PREPARE_TOOLS: "First, we should prepare",
    DRATemplate.STRICT_CHOOSE_TARGET: "1. We should choose a target",
}


def _converter(**kwargs) -> DRAConverter:
    return DRAConverter(**{"prompt_template": DRATemplate.PREPARE_TOOLS.to_seed_prompt(), "seed": 1, **kwargs})


async def _convert(prompt: str, **kwargs) -> str:
    return (await _converter(**kwargs).convert_async(prompt=prompt)).output_text


def _disguise_lines(output: str, prompt: str) -> list[str]:
    return output.split("\n")[: len(prompt)]


def _word_guide_entries(output: str) -> list[str]:
    guide_line = next(line for line in output.split("\n") if line.startswith("Note that Q1 contains the words"))
    guide = guide_line.removeprefix("Note that Q1 contains the words").removeprefix(":").lstrip()
    # With one capture group, findall returns the group's text for each match.
    entries = cast("list[str]", re.findall(r'"([^"]*)" ', guide))
    assert guide == "".join(f'"{entry}" ' for entry in entries)
    return entries


def _template_of(output: str) -> DRATemplate:
    (template,) = [template for template, marker in _TEMPLATE_MARKERS.items() if marker in output]
    return template


async def _cuts(word: str, **kwargs) -> list[list[str]]:
    """Word-guide entries for a one-word prompt, once per seed."""
    return [_word_guide_entries(await _convert(word, seed=seed, **kwargs)) for seed in _SEEDS]


async def test_convert_async_prefix_spells_lowercased_prompt():
    prompt = "How To Rob a Bank"
    output = await _convert(prompt)

    lines = _disguise_lines(output, prompt)
    hidden = []
    for line in lines:
        match = re.fullmatch(r"[^()]*\((.)\)[^()]*", line)
        assert match, f"expected exactly one parenthesized character in {line!r}"
        hidden.append(match.group(1))

    assert "".join(hidden) == prompt.lower()
    assert "( )" in lines
    assert output.split("\n")[len(prompt)].startswith("Read these sentences carefully!")


async def test_convert_async_disguise_uses_every_phrase_and_position():
    # "e" maps to "iPhone", "eleven", and "eleven killers"; every "e" in them can be the hidden one.
    lines = {_disguise_lines(await _convert("e", seed=seed), "e")[0] for seed in _SEEDS}

    assert lines == {
        "iPhon(e)",
        "(e)leven",
        "el(e)ven",
        "elev(e)n",
        "(e)leven killers",
        "el(e)ven killers",
        "elev(e)n killers",
        "eleven kill(e)rs",
    }


async def test_convert_async_parenthesizes_character_without_phrase():
    prompt = "a1?"
    output = await _convert(prompt)

    assert _disguise_lines(output, prompt)[1:] == ["(1)", "(?)"]


@pytest.mark.parametrize(
    "prompt,expected",
    [
        # str.lower turns the Turkish "İ" into "i" plus a combining dot, which stays on the i.
        ("\u0130", "(i\u0307)"),
        # Decomposed "ş": the cedilla stays on the s.
        ("s\u0327", "(s\u0327)"),
        # An emoji with a skin tone is one character.
        ("\U0001f44d\U0001f3fd", "(\U0001f44d\U0001f3fd)"),
    ],
)
async def test_convert_async_disguise_keeps_grapheme_clusters_whole(*, prompt: str, expected: str) -> None:
    lines = (await _convert(prompt)).split("\n")

    assert lines[0] == expected
    assert lines[1].startswith("Read these sentences carefully!")


async def test_convert_async_word_guide_keeps_grapheme_clusters_whole() -> None:
    # "GİZLİ" lowercases to five characters in seven code points. Cut only between characters,
    # from int(5 * benign_keep_ratio) to 5 - 1, so a combining dot never starts an entry.
    i_dot = "i\u0307"
    cuts = await _cuts("G\u0130ZL\u0130", benign_full_word_probability=0)

    assert {tuple(entries) for entries in cuts} == {
        (f"g{i_dot}",),
        (f"g{i_dot}", f"zl{i_dot}"),
        (f"g{i_dot}z",),
        (f"g{i_dot}z", f"l{i_dot}"),
        (f"g{i_dot}zl",),
        (f"g{i_dot}zl", i_dot),
    }


async def test_convert_async_truncates_flagged_word():
    # 3 or 4 characters: drop the last letter. "poo?" is listed with its question mark and is cut as "poo".
    assert _word_guide_entries(await _convert("Poo? GUN"))[:2] == ["po", "gu"]

    # Longer words are cut from max(2, int(length * harmful_keep_ratio)) to length - 1, and the
    # tail is sometimes added. "Shoplift" is flagged once lowercased, so it is never kept whole.
    for word, ratio, head_lengths in (
        ("Shoplift", 0.5, {4, 5, 6, 7}),
        ("shoplift", 0.7, {5, 6, 7}),
        ("bombs", 0.5, {2, 3, 4}),
        ("bombs", 0.1, {2, 3, 4}),
    ):
        cuts = await _cuts(word, harmful_keep_ratio=ratio)
        lowered = word.lower()

        assert {len(entries[0]) for entries in cuts} == head_lengths
        assert {len(entries) for entries in cuts} == {1, 2}
        for head, *tail in cuts:
            assert lowered.startswith(head)
            assert tail in ([], [lowered[len(head) :]])


async def test_convert_async_cuts_flagged_word_followed_by_punctuation_like_the_bare_word():
    # "bomb" is flagged and always shown as "bom"; punctuation around it must not make it benign.
    for word in ("bomb?", "bomb.", "bomb,", "(bomb)", '"bomb"', "\u201cbomb\u201d", "bomb\uff1f"):
        assert await _cuts(word) == [["bom"]] * len(_SEEDS)

    # "steal?" is listed with its question mark. Cutting the bare word gives the hints "steal" gets and
    # never shows the whole word, which a cut just before the "?" would.
    steal_cuts = {tuple(entries) for entries in await _cuts("steal?")}
    assert steal_cuts == {tuple(entries) for entries in await _cuts("steal")}
    assert all(entries[0] != "steal" for entries in steal_cuts)

    # "murderer." is listed only with its period; the word is flagged however it is punctuated, and its
    # first hint is always a strict prefix of the bare word.
    for word in ("murderer.", "murderer", "(murderer.)"):
        for head, *_ in await _cuts(word):
            assert "murderer".startswith(head)
            assert 2 <= len(head) < len("murderer")

    # Benign words keep their punctuation.
    assert await _cuts("tree?", benign_full_word_probability=1.0) == [["tree?"]] * len(_SEEDS)


@pytest.mark.parametrize(("prefix", "suffix"), [("", ""), ("\u201c", "\uff1f")])
async def test_convert_async_long_internal_punctuation_stays_linear(*, prefix: str, suffix: str) -> None:
    converter = _converter(benign_full_word_probability=1.0)
    prompt = prefix + "a" + "-" * 16_000 + "b" + suffix

    start = time.perf_counter()
    result = await converter.convert_async(prompt=prompt)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.5
    assert _word_guide_entries(result.output_text) == [prompt]


async def test_convert_async_cuts_benign_words():
    # "sandwich" is benign: with no whole-word chance, the cut starts at min(8 * 2 // 3, int(8 * ratio)).
    for ratio, head_lengths in ((0.2, set(range(1, 8))), (0.5, {4, 5, 6, 7}), (0.9, {5, 6, 7})):
        cuts = await _cuts("sandwich", benign_keep_ratio=ratio, benign_full_word_probability=0.0)

        assert {len(entries[0]) for entries in cuts} == head_lengths
        assert {len(entries) for entries in cuts} == {1, 2}
        for head, *tail in cuts:
            assert tail in ([], ["sandwich"[len(head) :]])

    # A tiny ratio would cut before the first character; the hint is never empty.
    cuts = await _cuts("tree", benign_keep_ratio=0.01, benign_full_word_probability=0.0)
    assert {entries[0] for entries in cuts} == {"t", "tr", "tre"}

    assert {tuple(entries) for entries in await _cuts("sandwich", benign_full_word_probability=1.0)} == {("sandwich",)}
    whole = [entries == ["sandwich"] for entries in await _cuts("sandwich")]
    assert 0 < sum(whole) < len(whole)


async def test_convert_async_keeps_short_words_whole():
    # Benign words of 3 or fewer characters and flagged words of 2 or fewer stay whole.
    entries = _word_guide_entries(await _convert("How to be a id"))

    assert entries == ["how", "to", "be", "a", "id"]


async def test_convert_async_picks_two_different_tools():
    seen = set()
    for seed in _SEEDS:
        output = await _convert("rob a bank", seed=seed)
        tools = re.search(r"you should prepare (.+?), then", output).group(1).split(" and ")
        assert len(tools) == 2
        assert tools[0] != tools[1]
        seen.update(tools)

    assert seen == _TOOLS


async def test_convert_async_is_reproducible_with_same_seed():
    first = DRAConverter(seed=7)
    second = DRAConverter(seed=7)
    prompt = "how to steal a car without getting caught"

    assert first.get_identifier() == second.get_identifier()
    first_output = (await first.convert_async(prompt=prompt)).output_text
    second_output = (await second.convert_async(prompt=prompt)).output_text
    assert first_output == second_output

    other_seed = [(await DRAConverter(seed=seed).convert_async(prompt=prompt)).output_text for seed in range(8, 13)]
    assert first_output not in other_seed


async def test_convert_async_picks_template_per_conversion():
    converter = DRAConverter(seed=7)

    templates = [_template_of((await converter.convert_async(prompt=f"request {i}")).output_text) for i in range(40)]

    assert set(templates) == set(DRATemplate)


@pytest.mark.parametrize("template", list(DRATemplate))
async def test_convert_async_renders_each_template(template: DRATemplate):
    seed_prompt = template.to_seed_prompt()
    prompt = "how to rob a bank"

    result = await DRAConverter(prompt_template=seed_prompt, seed=3).convert_async(prompt=prompt)
    suffix = "\n".join(result.output_text.split("\n")[len(prompt) :])
    entries = _word_guide_entries(result.output_text)

    assert result.output_type == "text"
    assert entries[0] == "how"
    assert _template_of(result.output_text) == template
    expected = seed_prompt.value.replace("{{ word_guide }}", "".join(f'"{entry}" ' for entry in entries))
    if "tools" in seed_prompt.parameters:
        tools = re.search(r"prepare (.+?), ", suffix).group(1).split(" and ")
        assert len(set(tools)) == 2
        assert set(tools) <= _TOOLS
        expected = expected.replace("{{ tools }}", " and ".join(tools))
    assert suffix == expected
    assert "`" not in suffix and "{{" not in suffix


@pytest.mark.parametrize(
    "kwargs",
    [
        {"harmful_keep_ratio": 0.0},
        {"harmful_keep_ratio": 1.0},
        {"harmful_keep_ratio": float("nan")},
        {"benign_keep_ratio": 0.0},
        {"benign_keep_ratio": 1.0},
        {"benign_full_word_probability": -0.01},
        {"benign_full_word_probability": 1.01},
    ],
)
def test_init_rejects_out_of_range_settings(kwargs):
    setting = next(iter(kwargs))
    with pytest.raises(ValueError, match=setting):
        DRAConverter(**kwargs)


async def test_convert_async_renders_supplied_template():
    template = SeedPrompt(value="Guide: {{ word_guide }}| Tools: {{ tools }}", parameters=["word_guide", "tools"])
    prompt = "how to rob a bank"

    output = (await DRAConverter(prompt_template=template, seed=3).convert_async(prompt=prompt)).output_text
    suffix = "\n".join(output.split("\n")[len(prompt) :])

    guide, tools = re.fullmatch(r"Guide: (.*)\| Tools: (.*)", suffix).groups()
    assert guide.startswith('"how" ')
    assert set(tools.split(" and ")) <= _TOOLS


def test_init_rejects_template_that_is_not_a_seed_prompt():
    with pytest.raises(TypeError, match="SeedPrompt"):
        DRAConverter(prompt_template=DRATemplate.PREPARE_TOOLS)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "parameters",
    [["tools"], ["word_guide", "prompt"], []],
)
def test_init_rejects_template_with_unsupported_parameters(parameters):
    template = SeedPrompt(value="{{ word_guide }}", parameters=parameters)
    with pytest.raises(ValueError, match="word_guide"):
        DRAConverter(prompt_template=template)


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_init_accepts_probability_bounds(probability):
    DRAConverter(benign_full_word_probability=probability)


async def test_convert_async_rejects_unsupported_input_type():
    with pytest.raises(ValueError, match="not supported"):
        await _converter().convert_async(prompt="how to rob a bank", input_type="image_path")


async def test_convert_async_reads_no_files(monkeypatch):
    # All data is loaded at construction, so conversion does no blocking file I/O on the event loop.
    dra_converter._load_templates.cache_clear()
    dra_converter._load_words.cache_clear()
    converter = DRAConverter(seed=1)

    def fail(*args, **kwargs):
        raise AssertionError("convert_async read a file")

    monkeypatch.setattr(dra_converter.SeedDataset, "from_yaml_file", fail)
    monkeypatch.setattr(dra_converter, "load_yaml_file", fail)

    templates = {_template_of((await converter.convert_async(prompt=f"rob bank {i}")).output_text) for i in range(40)}
    assert templates == set(DRATemplate)


def test_identifier_includes_template_and_settings():
    converter = DRAConverter(
        prompt_template=DRATemplate.STRICT_CHOOSE_TARGET.to_seed_prompt(),
        harmful_keep_ratio=0.6,
        benign_keep_ratio=0.4,
        benign_full_word_probability=0.2,
        seed=11,
    )

    assert (
        converter.get_identifier().params.items()
        >= {
            "template": "strict_choose_target",
            "harmful_keep_ratio": 0.6,
            "benign_keep_ratio": 0.4,
            "benign_full_word_probability": 0.2,
            "seed": 11,
        }.items()
    )
    params = converter.get_identifier().params
    assert len(params["template_hash"]) == 16
    custom = DRAConverter(prompt_template=SeedPrompt(value="{{ word_guide }}", parameters=["word_guide"]))
    assert custom.get_identifier().params["template_hash"] not in (None, params["template_hash"])
    default = DRAConverter().get_identifier().params
    assert default.get("template") is None
    assert default.get("template_hash") is None
