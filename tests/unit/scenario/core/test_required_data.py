# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Required data: datasets a scenario reads in full, apart from the population it limits."""

from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from unit.mocks import MockPromptTarget

from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackSeedGroup,
    DatasetSelectionMode,
    ScenarioDatasetOptions,
    ScenarioDatasetRequest,
    SeedDataset,
    SeedObjective,
)
from pyrit.scenario import (
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetSource,
    ResolvedDataset,
    Scenario,
    ScenarioRequiredData,
)
from pyrit.scenario.core import (
    AtomicAttack,
    AttackTechnique,
    BaselineAttackPolicy,
    DatasetConstraintError,
    ScenarioTechnique,
)
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SubStringScorer


def _dataset(name: str, count: int = 3) -> SeedDataset:
    return SeedDataset(
        dataset_name=name,
        seeds=[SeedObjective(value=f"{name}-{index}", dataset_name=name) for index in range(count)],
    )


def _provider(dataset: SeedDataset) -> MagicMock:
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = dataset.dataset_name
    provider.fetch_dataset_async = AsyncMock(return_value=dataset)
    return provider


def _require_count(count: int) -> Callable[[ResolvedDataset], None]:
    def _validate(resolved: ResolvedDataset) -> None:
        if len(resolved.seeds) != count:
            raise DatasetConstraintError(f"expected {count} seeds")

    return _validate


@pytest.mark.parametrize("max_size", [1, 5])
def test_required_sources_cannot_be_capped(*, max_size: int) -> None:
    with pytest.raises(DatasetConstraintError, match="read in full"):
        ScenarioRequiredData(sources=[DatasetSource(name="a"), DatasetSource(name="b", max_size=max_size)])


def test_required_data_needs_a_source() -> None:
    with pytest.raises(DatasetConstraintError, match="at least one"):
        ScenarioRequiredData(sources=[])


@pytest.mark.parametrize("max_size", ["default", "all", None])
def test_uncapped_sources_are_accepted(*, max_size: str | None) -> None:
    required = ScenarioRequiredData(sources=[DatasetSource(name="a", max_size=max_size)])

    assert required.dataset_names == ["a"]


@pytest.mark.usefixtures("patch_central_database")
async def test_load_never_fetches_a_missing_dataset_async() -> None:
    provider = _provider(_dataset("a"))
    required = ScenarioRequiredData(sources=[DatasetSource(name="a", provider=provider)])

    with pytest.raises(DatasetConstraintError, match="could not be loaded"):
        await required.load_async()
    provider.fetch_dataset_async.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
async def test_validators_run_on_every_read_async(*, sqlite_instance: SQLiteMemory) -> None:
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[_dataset("a", count=2)], added_by="test")
    required = ScenarioRequiredData(sources=[DatasetSource(name="a")], validators=[_require_count(3)])

    with pytest.raises(DatasetConstraintError, match="expected 3 seeds"):
        await required.load_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_named_read_reads_only_those_datasets_without_validators_async(*, sqlite_instance: SQLiteMemory) -> None:
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[_dataset("b", count=2)], added_by="test")
    # "a" is absent and the validator would reject "b", but a named read touches neither.
    required = ScenarioRequiredData(
        sources=[DatasetSource(name="a"), DatasetSource(name="b")], validators=[_require_count(3)]
    )

    seeds = await required.load_async(names=["b"])

    assert {name: [seed.value for seed in values] for name, values in seeds.items()} == {"b": ["b-0", "b-1"]}


async def test_named_read_rejects_a_dataset_that_is_not_required_async() -> None:
    required = ScenarioRequiredData(sources=[DatasetSource(name="a")])

    with pytest.raises(DatasetConstraintError, match=r"Not required datasets: \['c'\]"):
        await required.load_async(names=["c"])


@pytest.mark.usefixtures("patch_central_database")
async def test_filters_narrow_the_rows_that_are_read_async(*, sqlite_instance: SQLiteMemory) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value="kept", dataset_name="a", harm_categories=["cyber"]),
            SeedObjective(value="dropped", dataset_name="a", harm_categories=["violence"]),
        ],
        added_by="test",
    )
    required = ScenarioRequiredData(sources=[DatasetSource(name="a")], filters={"harm_categories": ["cyber"]})

    assert [seed.value for seed in (await required.load_async())["a"]] == ["kept"]


@pytest.mark.usefixtures("patch_central_database")
async def test_filters_that_match_nothing_fail_clearly_async(*, sqlite_instance: SQLiteMemory) -> None:
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[_dataset("a")], added_by="test")
    required = ScenarioRequiredData(sources=[DatasetSource(name="a")], filters={"harm_categories": ["missing"]})

    with pytest.raises(DatasetConstraintError, match="none match the configured filters"):
        await required.load_async()


def test_projection_lists_every_source_uncapped() -> None:
    provider = _provider(_dataset("b"))
    required = ScenarioRequiredData(sources=[DatasetSource(name="a"), DatasetSource(name="b", provider=provider)])

    projected = [(source.name, source.max_size, source.configured_provider) for source in required.project_sources()]

    assert projected == [
        ("a", "all", False),
        ("b", "all", True),
    ]


class TestApplyOverrides:
    _FIXED = ScenarioDatasetOptions(mode=DatasetSelectionMode.FIXED, per_dataset_limit=False)
    _ANY = ScenarioDatasetOptions()

    def _required(self) -> ScenarioRequiredData:
        return ScenarioRequiredData(sources=[DatasetSource(name="a"), DatasetSource(name="b")])

    @pytest.mark.parametrize("with_sources", [False, True])
    def test_filters_stay_on_the_request_for_the_population(self, *, with_sources: bool) -> None:
        sources = [{"name": "a"}, {"name": "b"}] if with_sources else None
        request = ScenarioDatasetRequest.model_validate({"sources": sources, "filters": {"harm_categories": ["cyber"]}})

        remaining = self._required().apply_overrides(request=request, options=self._FIXED, population_names=[])

        assert remaining.filters == {"harm_categories": ["cyber"]}

    def test_with_sources_merges_filters_and_keeps_validators(self) -> None:
        def validator(_: ResolvedDataset) -> None:
            pass

        original = ScenarioRequiredData(
            sources=[DatasetSource(name="a")], validators=[validator], filters={"data_types": ["text"]}
        )

        copied = original.with_sources(sources=original.sources, filters={"harm_categories": ["cyber"]})

        assert copied.filters == {"data_types": ["text"], "harm_categories": ["cyber"]}
        assert copied._validators == [validator]

    def test_empty_request_stays_empty(self) -> None:
        remaining = self._required().apply_overrides(
            request=ScenarioDatasetRequest(), options=self._FIXED, population_names=[]
        )

        assert remaining == ScenarioDatasetRequest()

    def test_population_sources_pass_through(self) -> None:
        request = ScenarioDatasetRequest.model_validate({"sources": [{"name": "a"}, {"name": "b"}, {"name": "c"}]})

        remaining = self._required().apply_overrides(request=request, options=self._ANY, population_names=["c"])

        assert [source.name for source in remaining.sources or []] == ["c"]

    @pytest.mark.parametrize(
        ("sources", "options", "error"),
        [
            ([{"name": "b"}, {"name": "a"}], _FIXED, "fixed: a, b"),
            ([{"name": "a"}], _FIXED, "fixed: a, b"),
            ([{"name": "a"}, {"name": "b"}, {"name": "c"}], _FIXED, "fixed: a, b"),
            ([{"name": "a"}, {"name": "c"}], _ANY, "can't be deselected: b"),
            ([{"name": "a", "max_size": 2}, {"name": "b"}], _ANY, "can't be capped"),
            ([{"name": "a", "max_size": "all"}, {"name": "b"}], _ANY, "can't be capped"),
            ([{"name": "a"}, {"name": "b"}], _ANY, r"at least one population dataset .*defaults: c"),
        ],
    )
    def test_unsupported_edits_fail_clearly(
        self, *, sources: list[dict[str, object]], options: ScenarioDatasetOptions, error: str
    ) -> None:
        request = ScenarioDatasetRequest.model_validate({"sources": sources})
        population = ["c"] if options is self._ANY else []

        with pytest.raises(DatasetConstraintError, match=error):
            self._required().apply_overrides(request=request, options=options, population_names=population)

    def test_scenarios_without_overrides_reject_required_edits(self) -> None:
        request = ScenarioDatasetRequest.model_validate({"sources": [{"name": "a"}, {"name": "b"}]})

        with pytest.raises(DatasetConstraintError, match="does not support dataset overrides"):
            self._required().apply_overrides(
                request=request,
                options=ScenarioDatasetOptions(supports_overrides=False),
                population_names=[],
            )


def _versioned(name: str, version: str) -> SeedDataset:
    return SeedDataset(
        dataset_name=name,
        seeds=[SeedObjective(value=f"{version}-{name}-{index}", dataset_name=name) for index in range(2)],
    )


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _TemplatesAndRecordsScenario(Scenario):
    """Required ``templates`` and a selectable ``records`` population that only assemble at the same version."""

    BASELINE_ATTACK_POLICY = BaselineAttackPolicy.Forbidden

    def __init__(self, *, templates: MagicMock, records: MagicMock, compound: bool = False) -> None:
        self._templates = templates
        population = DatasetAttackConfiguration(sources=[DatasetSource(name="records", provider=records)])
        super().__init__(
            version=1,
            technique_class=_Technique,
            objective_scorer=SubStringScorer(substring="yes"),
            # A compound names its datasets through children, so its own ``sources`` is empty.
            default_dataset_config=(
                CompoundDatasetAttackConfiguration(configurations=[population]) if compound else population
            ),
        )

    def get_required_data(self) -> ScenarioRequiredData:
        return ScenarioRequiredData(sources=[DatasetSource(name="templates", provider=self._templates)])

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        assert self._required_data is not None
        templates = (await self._required_data.load_async())["templates"]
        groups = await self._dataset_config.get_attack_groups_by_dataset_async(apply_sampling=apply_sampling)
        versions = {seed.value.split("-")[0] for seed in templates} | {
            seed.value.split("-")[0] for group in groups["records"] for seed in group.seeds
        }
        if len(versions) != 1:
            raise DatasetConstraintError(f"templates and records disagree: {sorted(versions)}")
        return groups

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name="direct",
                attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=context.objective_target)),
                seed_groups=list(context.seed_groups),
            )
        ]


async def _initialize_async(
    *, templates: SeedDataset, records: SeedDataset, overrides: dict[str, Any], compound: bool = False
) -> None:
    scenario = _TemplatesAndRecordsScenario(
        templates=_provider(templates), records=_provider(records), compound=compound
    )
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "dataset_overrides": overrides})
    await scenario.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("compound", [False, True])
async def test_missing_required_data_loads_with_the_population_and_stored_data_wins_async(
    *, sqlite_instance: SQLiteMemory, compound: bool
) -> None:
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[_versioned("records", "v1")], added_by="test")

    # The provider's newer records are never fetched, so the two versions still agree.
    await _initialize_async(
        templates=_versioned("templates", "v1"), records=_versioned("records", "v2"), overrides={}, compound=compound
    )

    for name in ("templates", "records"):
        assert [seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=name)] == [
            f"v1-{name}-0",
            f"v1-{name}-1",
        ]


@pytest.mark.usefixtures("patch_central_database")
async def test_selecting_only_required_data_does_not_restore_the_default_population_async() -> None:
    with pytest.raises(DatasetConstraintError, match="at least one population dataset"):
        await _initialize_async(
            templates=_versioned("templates", "v1"),
            records=_versioned("records", "v1"),
            overrides={"sources": [{"name": "templates"}]},
        )


def _assembled(count: int) -> dict[str, list[AttackSeedGroup]]:
    return {"assembled": [AttackSeedGroup(seeds=[SeedObjective(value=f"objective-{index}")]) for index in range(count)]}


def test_source_free_limiter_validates_and_limits_assembled_groups() -> None:
    seen: list[int] = []
    config = DatasetAttackConfiguration(max_total=1, validators=[lambda resolved: seen.append(len(resolved.seeds))])

    selected = config.select_assembled_groups(groups_by_population=_assembled(4))

    assert seen == [4]
    assert sum(len(groups) for groups in selected.values()) == 1


@pytest.mark.parametrize(
    ("config", "error"),
    [
        (DatasetAttackConfiguration(sources=[DatasetSource(name="records")]), "can't be combined"),
        # A compound has no root sources even when a child names one, so its root must reject it outright.
        (
            CompoundDatasetAttackConfiguration(
                configurations=[DatasetAttackConfiguration(sources=[DatasetSource(name="records")], max_total=1)]
            ),
            "compound configuration",
        ),
        (
            CompoundDatasetAttackConfiguration(configurations=[DatasetAttackConfiguration(max_total=1)]),
            "compound configuration",
        ),
    ],
)
def test_limiters_whose_rules_cannot_apply_to_assembled_groups_fail_clearly(
    *, config: DatasetAttackConfiguration, error: str
) -> None:
    with pytest.raises(DatasetConstraintError, match=error):
        config.select_assembled_groups(groups_by_population=_assembled(4))


def test_compound_limiter_never_skips_its_children_rules() -> None:
    seen: list[int] = []
    child = DatasetAttackConfiguration(
        sources=[DatasetSource(name="records")],
        max_total=1,
        validators=[lambda resolved: seen.append(len(resolved.seeds))],
    )

    with pytest.raises(DatasetConstraintError, match="compound configuration"):
        CompoundDatasetAttackConfiguration(configurations=[child]).select_assembled_groups(
            groups_by_population=_assembled(4)
        )

    assert seen == []
