# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A run draws the seed groups it can use, up to one maximum, and says what it kept and skipped."""

import uuid
from collections.abc import Callable, Collection
from typing import Any

import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import AttackSeedGroup, SeedGroupQuery, SeedObjective, SeedPrompt
from pyrit.scenario.core import DatasetConstraintError, seed_group_draw
from pyrit.scenario.core.seed_group_draw import (
    AttackSeedGroupCompatibility,
    AttackSeedGroupDrawer,
    AttackSeedGroupDrawResult,
    _AttackSeedGroupCheck,
)


async def _add_objectives_async(memory: MemoryInterface, **counts: int) -> None:
    await memory.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=f"{name} {index}", dataset_name=name, harm_categories=[name])
            for name, count in counts.items()
            for index in range(count)
        ],
        added_by="test",
    )


def _accept_all(
    seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, uncovered_techniques: Collection[str]
) -> dict[int, AttackSeedGroupCompatibility]:
    return {id(group): AttackSeedGroupCompatibility() for groups in seed_groups_by_dataset.values() for group in groups}


def _check_by_value(check_value: Callable[[str], AttackSeedGroupCompatibility]) -> _AttackSeedGroupCheck:
    def check(
        seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, uncovered_techniques: Collection[str]
    ) -> dict[int, AttackSeedGroupCompatibility]:
        return {
            id(group): check_value(group.objective.value)
            for groups in seed_groups_by_dataset.values()
            for group in groups
        }

    return check


async def _draw_async(
    memory: MemoryInterface,
    *names: str,
    max_seed_groups: int | str = 10,
    check_seed_groups: _AttackSeedGroupCheck = _accept_all,
    techniques: Collection[str] = (),
    required_types: Collection[str] = (),
    **query: list[str],
) -> AttackSeedGroupDrawResult:
    return await AttackSeedGroupDrawer(
        query=SeedGroupQuery(dataset_names=list(names), max_seed_groups=max_seed_groups, **query),
        techniques=techniques,
        required_types=list(required_types),
        get_seed_group_type=lambda name, _: name,
        check_seed_groups=check_seed_groups,
    ).draw_async(memory=memory)


async def test_draw_keeps_a_random_sample_up_to_the_maximum_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=60, airt_violence=60)

    samples = []
    for _ in range(3):
        draw = await _draw_async(sqlite_instance, "airt_hate", "airt_violence")
        groups = [group for kept in draw.seed_groups_by_dataset.values() for group in kept]
        assert len(groups) == len({group.objective.value for group in groups}) == draw.report.kept_count == 10
        assert all(
            group.objective.dataset_name == name for name, kept in draw.seed_groups_by_dataset.items() for group in kept
        )
        samples.append({group.objective.value for group in groups})

    assert len({frozenset(sample) for sample in samples}) > 1


async def test_draw_all_keeps_everything_without_a_check_limit_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_group_draw, "_MINIMUM_CHECK_LIMIT", 5)
    monkeypatch.setattr(seed_group_draw, "_SEED_GROUPS_READ_AT_ONCE", 7)
    await _add_objectives_async(sqlite_instance, airt_hate=30)

    draw = await _draw_async(sqlite_instance, "airt_hate", max_seed_groups="all")

    assert draw.report.kept_count == draw.report.checked_count == 30
    assert not draw.report.reached_check_limit


async def test_draw_skips_what_the_run_cannot_use_and_counts_why_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=20, airt_violence=8)
    check = _check_by_value(
        lambda value: AttackSeedGroupCompatibility(skip_reason="It has no image." if "hate" in value else None)
    )

    draw = await _draw_async(sqlite_instance, "airt_hate", "airt_violence", check_seed_groups=check)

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
    assert [entry.nothing_checked_reason for entry in draw.report.datasets] == [None, "has no objectives"]
    assert filtered.report.kept_count == 3
    assert filtered.report.datasets[1].nothing_checked_reason == "has no objectives that match the filters"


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
    monkeypatch.setattr(seed_group_draw, "_MINIMUM_CHECK_LIMIT", 40)
    await _add_objectives_async(sqlite_instance, airt_hate=100)
    refuse_all = _check_by_value(lambda _: AttackSeedGroupCompatibility(skip_reason="No."))

    draw = await _draw_async(sqlite_instance, "airt_hate", max_seed_groups=2, check_seed_groups=refuse_all)
    exact = await _draw_async(sqlite_instance, "airt_hate", max_seed_groups=5, check_seed_groups=refuse_all)

    assert (draw.report.checked_count, draw.report.kept_count, draw.report.reached_check_limit) == (40, 0, True)
    assert draw.report.text.endswith(
        "Stopped after checking 40 seed groups with 0 of 2. Try again, choose other datasets, or loosen the filters."
    )
    assert (exact.report.checked_count, exact.report.reached_check_limit) == (100, False), "Everything was checked."


async def test_draw_reports_a_dataset_the_check_limit_left_out_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_group_draw, "_MINIMUM_CHECK_LIMIT", 20)
    await _add_objectives_async(sqlite_instance, airt_hate=60)
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="a prompt", data_type="text", dataset_name="or_bench")], added_by="test"
    )

    draw = await _draw_async(sqlite_instance, "airt_hate", "or_bench", max_seed_groups=1)

    assert draw.report.datasets[1].nothing_checked_reason == "has no seed groups among the 20 checked"


async def test_draw_keeps_a_seed_group_for_each_type_and_technique_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, common=400, rare=1)

    def check_value(value: str) -> AttackSeedGroupCompatibility:
        if value == "common 7":
            return AttackSeedGroupCompatibility(compatible_techniques=frozenset({"crescendo"}))
        return AttackSeedGroupCompatibility(compatible_techniques=frozenset({"tap"}))

    for _ in range(3):
        draw = await _draw_async(
            sqlite_instance,
            "common",
            "rare",
            max_seed_groups=3,
            check_seed_groups=_check_by_value(check_value),
            techniques=["crescendo", "tap", "never"],
            required_types=["common", "rare", "missing"],
        )
        assert len(draw.seed_groups_by_dataset["rare"]) == 1
        assert "common 7" in {group.objective.value for group in draw.seed_groups_by_dataset["common"]}
        assert draw.report.kept_count == 3
        assert draw.report.techniques_without_compatible_seed_groups == ["never"]
        assert "No seed group for: never." in draw.report.text


async def test_draw_says_the_maximum_left_a_technique_out_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=2)
    check = _check_by_value(
        lambda value: AttackSeedGroupCompatibility(
            compatible_techniques=frozenset({"tap" if value.endswith("0") else "flip"})
        )
    )
    techniques = ["flip", "tap", "never"]

    draw = await _draw_async(
        sqlite_instance, "airt_hate", max_seed_groups=1, check_seed_groups=check, techniques=techniques
    )
    raised = await _draw_async(
        sqlite_instance, "airt_hate", max_seed_groups=2, check_seed_groups=check, techniques=techniques
    )

    assert draw.report.techniques_left_out_by_maximum == ["tap"]
    assert (
        draw.report.techniques_without_compatible_seed_groups
        == raised.report.techniques_without_compatible_seed_groups
        == ["never"]
    )
    assert "The maximum of 1 left out every seed group for: tap." in draw.report.text
    assert raised.report.techniques_left_out_by_maximum == []


async def test_draw_prefers_a_seed_group_of_a_required_type_that_a_technique_can_use_async(
    sqlite_instance: MemoryInterface,
) -> None:
    await _add_objectives_async(sqlite_instance, common=1, rare=200)
    check = _check_by_value(
        lambda value: AttackSeedGroupCompatibility(
            compatible_techniques=frozenset({"tap"} if value in ("common 0", "rare 5") else ())
        )
    )

    draw = await _draw_async(
        sqlite_instance,
        "common",
        "rare",
        max_seed_groups=2,
        check_seed_groups=check,
        techniques=["tap"],
        required_types=["common", "rare"],
    )

    assert [group.objective.value for group in draw.seed_groups_by_dataset["rare"]] == ["rare 5"]


async def test_draw_reads_no_other_batch_only_for_a_missing_technique_async(
    sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_group_draw, "_SEED_GROUPS_READ_AT_ONCE", 60)
    await _add_objectives_async(sqlite_instance, airt_hate=200)

    draw = await _draw_async(sqlite_instance, "airt_hate", max_seed_groups=5, techniques=["never"])

    assert draw.report.checked_count == 60


async def test_draw_refuses_a_maximum_too_small_for_each_type_it_finds_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, first=5, second=5)

    with pytest.raises(DatasetConstraintError, match="The maximum must be at least 2.*first, second"):
        await _draw_async(
            sqlite_instance, "first", "second", max_seed_groups=1, required_types=["first", "second", "missing"]
        )

    draw = await _draw_async(sqlite_instance, "first", max_seed_groups=1, required_types=["first", "second"])
    assert draw.report.kept_count == 1, "A type the datasets don't hold needs no room."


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
    assert draw.report.skip_reasons[0].count == 1
    assert draw.report.skip_reasons[0].reason.startswith("It can't form a seed group: ")


async def test_report_groups_the_rarest_reasons_async(sqlite_instance: MemoryInterface) -> None:
    await _add_objectives_async(sqlite_instance, airt_hate=20)
    check = _check_by_value(lambda value: AttackSeedGroupCompatibility(skip_reason=f"Reason {value}."))

    draw = await _draw_async(sqlite_instance, "airt_hate", check_seed_groups=check)

    assert len(draw.report.skip_reasons) == seed_group_draw._MAX_REPORTED_SKIP_REASONS
    assert draw.report.skip_reasons[-1].reason == "Other reasons."
    assert sum(skip.count for skip in draw.report.skip_reasons) == 20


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
