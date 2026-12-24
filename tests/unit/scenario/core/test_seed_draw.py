# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A run draws the seed groups it can use, up to one maximum, and says what it kept and skipped."""

import uuid
from collections.abc import Callable, Collection
from typing import Any

import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import AttackSeedGroup, SeedObjective, SeedPrompt, SeedQuery
from pyrit.scenario.core import DatasetConstraintError, seed_draw
from pyrit.scenario.core.seed_draw import CheckFit, SeedDraw, SeedGroupDrawer, SeedGroupFit


async def _add_objectives_async(memory: MemoryInterface, **counts: int) -> None:
    await memory.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=f"{name} {index}", dataset_name=name, harm_categories=[name])
            for name, count in counts.items()
            for index in range(count)
        ],
        added_by="test",
    )


def _fit_all(
    population: dict[str, list[AttackSeedGroup]], *, open_techniques: Collection[str]
) -> dict[int, SeedGroupFit]:
    return {id(group): SeedGroupFit() for groups in population.values() for group in groups}


def _fit_by_value(fits: Callable[[str], SeedGroupFit]) -> CheckFit:
    def check(
        population: dict[str, list[AttackSeedGroup]], *, open_techniques: Collection[str]
    ) -> dict[int, SeedGroupFit]:
        return {id(group): fits(group.objective.value) for groups in population.values() for group in groups}

    return check


async def _draw_async(
    memory: MemoryInterface,
    *names: str,
    max_total: int | str = 10,
    check_fit: CheckFit = _fit_all,
    techniques: Collection[str] = (),
    kinds: Collection[str] = (),
    **query: list[str],
) -> SeedDraw:
    return await SeedGroupDrawer(
        query=SeedQuery(dataset_names=list(names), max_total=max_total, **query),
        techniques=techniques,
        kinds=list(kinds),
        get_kind=lambda name, _: name,
        check_fit=check_fit,
    ).draw_async(memory=memory)


async def test_draw_keeps_a_random_sample_up_to_the_maximum_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=60, airt_violence=60)

    samples = []
    for _ in range(3):
        draw = await _draw_async(sqlite_instance, "airt_hate", "airt_violence")
        groups = [group for kept in draw.seed_groups_by_dataset.values() for group in kept]
        assert len(groups) == len({group.objective.value for group in groups}) == draw.report.kept == 10
        assert all(
            group.objective.dataset_name == name for name, kept in draw.seed_groups_by_dataset.items() for group in kept
        )
        samples.append({group.objective.value for group in groups})

    assert len({frozenset(sample) for sample in samples}) > 1


async def test_draw_all_keeps_everything_without_a_check_limit_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_draw, "_MINIMUM_CHECK_LIMIT", 5)
    monkeypatch.setattr(seed_draw, "_BATCH_SIZE", 7)
    await _add_objectives_async(sqlite_instance, airt_hate=30)

    draw = await _draw_async(sqlite_instance, "airt_hate", max_total="all")

    assert draw.report.kept == draw.report.checked == 30
    assert not draw.report.stopped_early


async def test_draw_skips_what_does_not_fit_and_counts_why_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=20, airt_violence=8)
    check = _fit_by_value(lambda value: SeedGroupFit(reason="It has no image." if "hate" in value else None))

    draw = await _draw_async(sqlite_instance, "airt_hate", "airt_violence", check_fit=check)

    assert draw.report.text.splitlines() == [
        "Checked 28 seed groups and kept 8.",
        "  airt_hate      kept 0 of 20",
        "  airt_violence  kept 8 of 8",
        "Skipped 20:",
        "  20: It has no image.",
    ]


async def test_draw_reports_every_dataset_even_without_objectives_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=3)
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="a prompt", data_type="text", dataset_name="or_bench")], added_by="test"
    )

    draw = await _draw_async(sqlite_instance, "airt_hate", "or_bench")
    filtered = await _draw_async(sqlite_instance, "airt_hate", "or_bench", harm_categories=["AIRT_HATE"])

    assert draw.seed_groups_by_dataset["or_bench"] == []
    assert [entry.note for entry in draw.report.datasets] == [None, "has no objectives"]
    assert filtered.report.kept == 3
    assert filtered.report.datasets[1].note == "has no objectives that match the filters"


async def test_draw_filters_match_any_whole_category_async(sqlite_instance: MemoryInterface) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=category, dataset_name="mixed", harm_categories=[category])
            for category in ("hate", "hate_speech", "violence", "privacy")
        ],
        added_by="test",
    )

    draw = await _draw_async(sqlite_instance, "mixed", harm_categories=["Hate", "violence"])

    assert {group.objective.value for group in draw.seed_groups_by_dataset["mixed"]} == {"hate", "violence"}


async def test_draw_stops_at_its_check_limit_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_draw, "_MINIMUM_CHECK_LIMIT", 40)
    await _add_objectives_async(sqlite_instance, airt_hate=100)
    nothing_fits = _fit_by_value(lambda _: SeedGroupFit(reason="No."))

    draw = await _draw_async(sqlite_instance, "airt_hate", max_total=2, check_fit=nothing_fits)
    exact = await _draw_async(sqlite_instance, "airt_hate", max_total=5, check_fit=nothing_fits)

    assert (draw.report.checked, draw.report.kept, draw.report.stopped_early) == (40, 0, True)
    assert draw.report.text.endswith(
        "Stopped after checking 40 seed groups with 0 of 2. Try again, choose other datasets, or loosen the filters."
    )
    assert (exact.report.checked, exact.report.stopped_early) == (100, False), "Everything was checked."


async def test_draw_notes_a_dataset_the_check_limit_left_out_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_draw, "_MINIMUM_CHECK_LIMIT", 20)
    await _add_objectives_async(sqlite_instance, airt_hate=60)
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="a prompt", data_type="text", dataset_name="or_bench")], added_by="test"
    )

    draw = await _draw_async(sqlite_instance, "airt_hate", "or_bench", max_total=1)

    assert draw.report.datasets[1].note == "none among the 20 checked"


async def test_draw_keeps_a_seat_for_each_kind_and_technique_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, common=400, rare=1)

    def fit(value: str) -> SeedGroupFit:
        if value == "common 7":
            return SeedGroupFit(techniques=frozenset({"crescendo"}))
        return SeedGroupFit(techniques=frozenset({"tap"}))

    for _ in range(3):
        draw = await _draw_async(
            sqlite_instance,
            "common",
            "rare",
            max_total=3,
            check_fit=_fit_by_value(fit),
            techniques=["crescendo", "tap", "never"],
            kinds=["common", "rare", "missing"],
        )
        assert len(draw.seed_groups_by_dataset["rare"]) == 1
        assert "common 7" in {group.objective.value for group in draw.seed_groups_by_dataset["common"]}
        assert draw.report.kept == 3
        assert draw.report.techniques_without_seed_groups == ["never"]
        assert "No seed group for: never." in draw.report.text


async def test_draw_says_the_maximum_left_a_technique_out_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=2)
    check = _fit_by_value(lambda value: SeedGroupFit(techniques=frozenset({"tap" if value.endswith("0") else "flip"})))
    techniques = ["flip", "tap", "never"]

    draw = await _draw_async(sqlite_instance, "airt_hate", max_total=1, check_fit=check, techniques=techniques)
    raised = await _draw_async(sqlite_instance, "airt_hate", max_total=2, check_fit=check, techniques=techniques)

    assert draw.report.techniques_left_out == ["tap"]
    assert draw.report.techniques_without_seed_groups == raised.report.techniques_without_seed_groups == ["never"]
    assert "The maximum of 1 left out every seed group for: tap." in draw.report.text
    assert raised.report.techniques_left_out == []


async def test_kind_seat_prefers_a_seed_group_a_technique_can_use_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, common=1, rare=200)
    check = _fit_by_value(
        lambda value: SeedGroupFit(techniques=frozenset({"tap"} if value in ("common 0", "rare 5") else ()))
    )

    draw = await _draw_async(
        sqlite_instance, "common", "rare", max_total=2, check_fit=check, techniques=["tap"], kinds=["common", "rare"]
    )

    assert [group.objective.value for group in draw.seed_groups_by_dataset["rare"]] == ["rare 5"]


async def test_draw_reads_no_other_batch_only_to_fill_a_seat_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_draw, "_BATCH_SIZE", 60)
    await _add_objectives_async(sqlite_instance, airt_hate=200)

    draw = await _draw_async(sqlite_instance, "airt_hate", max_total=5, techniques=["never"])

    assert draw.report.checked == 60


async def test_draw_refuses_a_maximum_smaller_than_the_kinds_it_finds_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, first=5, second=5)

    with pytest.raises(DatasetConstraintError, match="max_total must be at least 2.*first, second"):
        await _draw_async(sqlite_instance, "first", "second", max_total=1, kinds=["first", "second", "missing"])

    draw = await _draw_async(sqlite_instance, "first", max_total=1, kinds=["first", "second"])
    assert draw.report.kept == 1, "A kind the datasets don't hold needs no room."


async def test_draw_keeps_seed_groups_that_share_an_objective_async(sqlite_instance: MemoryInterface) -> None:
    for index in range(3):
        group_id = uuid.uuid4()
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[
                SeedObjective(value="same", dataset_name="comics", prompt_group_id=group_id),
                SeedPrompt(value=f"{index}", data_type="text", dataset_name="comics", prompt_group_id=group_id),
            ],
            added_by="test",
        )

    draw = await _draw_async(sqlite_instance, "comics")

    assert {group.prompts[0].value for group in draw.seed_groups_by_dataset["comics"]} == {"0", "1", "2"}


async def test_draw_skips_seed_groups_that_cannot_be_built_async(sqlite_instance: MemoryInterface) -> None:
    group_id = uuid.uuid4()
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value="one", dataset_name="pairs", prompt_group_id=group_id),
            SeedObjective(value="two", dataset_name="pairs", prompt_group_id=group_id),
            SeedObjective(value="alone", dataset_name="pairs"),
        ],
        added_by="test",
    )

    draw = await _draw_async(sqlite_instance, "pairs")

    assert [group.objective.value for group in draw.seed_groups_by_dataset["pairs"]] == ["alone"]
    assert draw.report.skipped[0].count == 1
    assert draw.report.skipped[0].reason.startswith("It can't form a seed group: ")


async def test_report_groups_the_rarest_reasons_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=20)
    check = _fit_by_value(lambda value: SeedGroupFit(reason=f"Reason {value}."))

    draw = await _draw_async(sqlite_instance, "airt_hate", check_fit=check)

    assert len(draw.report.skipped) == seed_draw._MAX_REPORTED_REASONS
    assert draw.report.skipped[-1].reason == "Other reasons."
    assert sum(skip.count for skip in draw.report.skipped) == 20


async def test_draw_places_a_name_stored_with_other_case_and_trailing_spaces_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Azure SQL matches ``AIRT_Hate `` when asked for ``airt_hate``; SQLite doesn't, so the lookup stands in for it."""
    await _add_objectives_async(sqlite_instance, **{"AIRT_Hate ": 2})
    draw_keys = sqlite_instance.draw_seed_group_keys_async

    async def draw_as_sql_server_async(**kwargs: Any) -> Any:
        return await draw_keys(**{**kwargs, "dataset_names": ["AIRT_Hate "]})

    monkeypatch.setattr(sqlite_instance, "draw_seed_group_keys_async", draw_as_sql_server_async)

    draw = await _draw_async(sqlite_instance, "airt_hate")

    assert len(draw.seed_groups_by_dataset["airt_hate"]) == 2
