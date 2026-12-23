# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the DatasetConfiguration base class and DatasetAttackConfiguration."""

from contextlib import nullcontext
from typing import Any, assert_type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackSeedGroup,
    IndeterminateDatasetSize,
    SeedDataset,
    SeedGroup,
    SeedObjective,
    SeedPrompt,
    scenario_dataset_size_from_limit,
)
from pyrit.scenario import (
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetConfiguration,
    DatasetFetchPolicy,
    DatasetSource,
    DatasetSourceKind,
    ResolvedDataset,
)
from pyrit.scenario.core import (
    INLINE_DATASET_NAME,
    DatasetConstraintError,
    require_nonempty,
)
from pyrit.scenario.core.dataset_configuration import (
    forbid_inline_seeds,
    require_harm_categories,
    require_inline_seeds,
    require_min_size,
    require_seed_type,
    restrict_dataset_names,
)

MEMORY_PATCH_TARGET = "pyrit.scenario.core.dataset_configuration.CentralMemory.get_memory_instance"
PROVIDER_PATCH_TARGET = "pyrit.datasets.SeedDatasetProvider"


def resolved(
    *seeds: SeedObjective | SeedPrompt,
    source_kind: DatasetSourceKind = DatasetSourceKind.MEMORY,
    dataset_names: tuple[str, ...] = (),
) -> ResolvedDataset:
    """Build a ResolvedDataset from inline seeds for validator tests."""
    return ResolvedDataset(seeds=list(seeds), source_kind=source_kind, dataset_names=dataset_names)


@pytest.fixture
def mock_memory() -> MagicMock:
    """A stand-in CentralMemory whose ``get_seeds`` returns nothing by default."""
    memory = MagicMock(spec=MemoryInterface)
    memory.get_seed_dataset_names_async = AsyncMock(return_value=[])
    memory.get_seeds_async = AsyncMock(return_value=[])
    memory.get_seed_groups_async = AsyncMock(return_value=[])
    memory.add_seed_datasets_to_memory_async = AsyncMock()
    return memory


@pytest.fixture(autouse=True)
def patch_memory(mock_memory: MagicMock):
    """Patch ``CentralMemory.get_memory_instance`` so configs resolve against ``mock_memory``."""
    with patch(MEMORY_PATCH_TARGET, return_value=mock_memory):
        yield mock_memory


@pytest.fixture
def sample_seed_group() -> SeedGroup:
    """A SeedGroup carrying exactly one objective and one prompt."""
    return SeedGroup(seeds=[SeedObjective(value="Test objective"), SeedPrompt(value="Test prompt")])


@pytest.fixture
def sample_seed_groups() -> list[SeedGroup]:
    """Three distinct SeedGroups, each with one objective and one prompt."""
    return [
        SeedGroup(seeds=[SeedObjective(value="o1"), SeedPrompt(value="p1")]),
        SeedGroup(seeds=[SeedObjective(value="o2"), SeedPrompt(value="p2")]),
        SeedGroup(seeds=[SeedObjective(value="o3"), SeedPrompt(value="p3")]),
    ]


def make_objectives(*values: str) -> list[SeedObjective]:
    """Build a list of SeedObjective seeds (each becomes its own attack group)."""
    return [SeedObjective(value=v) for v in values]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [({}, 8), ({"max_total": None}, 8), ({"max_total": "all"}, 8), ({"max_total": 2}, 2)],
)
async def test_default_limit_and_explicit_overrides(*, kwargs: dict[str, int | str | None], expected: int) -> None:
    config = DatasetAttackConfiguration(seeds=make_objectives(*(str(index) for index in range(8))), **kwargs)
    groups = await config.get_attack_seed_groups_async()
    assert len(groups) == expected
    assert len(await config.get_attack_seed_groups_async(apply_sampling=False)) == 8


@pytest.mark.parametrize(("outer_limit", "expected"), [(None, 10), (3, 3), (20, 10)])
def test_compound_budget_combines_children_before_outer_cap(*, outer_limit: int | None, expected: int) -> None:
    config = CompoundDatasetAttackConfiguration(
        configurations=[
            CompoundDatasetAttackConfiguration(
                configurations=[
                    DatasetAttackConfiguration(sources=[DatasetSource(name=name)], max_per_dataset=3)
                    for name in ("a", "b")
                ]
            ),
            DatasetAttackConfiguration(sources=[DatasetSource(name="c"), DatasetSource(name="d")], max_total=4),
        ],
        max_total=outer_limit,
    )
    assert config.get_size_budget() == scenario_dataset_size_from_limit(expected)


@pytest.mark.parametrize(("outer_limit", "expected"), [(None, "all"), (7, 7)])
def test_unlimited_child_budget_needs_outer_limit(*, outer_limit: int | None, expected: int | str) -> None:
    config = CompoundDatasetAttackConfiguration(
        configurations=[
            DatasetAttackConfiguration(sources=[DatasetSource(name="a")], max_per_dataset="all", max_total="all"),
            DatasetAttackConfiguration(sources=[DatasetSource(name="b")]),
        ],
        max_total=outer_limit,
    )
    assert config.get_size_budget() == scenario_dataset_size_from_limit(expected)


def test_per_dataset_default_does_not_add_implicit_compound_cap() -> None:
    with pytest.warns(DeprecationWarning, match=r"per_dataset.*removed in 1\.4\.0"):
        config = CompoundDatasetAttackConfiguration.per_dataset(dataset_names=["a", "b"])
    assert config.get_size_budget() == scenario_dataset_size_from_limit(10)
    assert config.max_total == "all"


def test_general_dataset_default_remains_uncapped() -> None:
    config = DatasetConfiguration(seeds=make_objectives(*(str(index) for index in range(8))))
    assert config.max_total == "all"
    assert config.get_size_budget() == scenario_dataset_size_from_limit("all")
    assert config._apply_max_dataset_size(list(range(8))) == list(range(8))


def test_canonical_dataset_selection_does_not_warn(recwarn: pytest.WarningsRecorder) -> None:
    config = DatasetAttackConfiguration(
        sources=[DatasetSource(name="d1")], max_total=3, fetch=DatasetFetchPolicy.ALWAYS
    )
    config.max_total = 2
    config = config.with_overrides(fetch=DatasetFetchPolicy.IF_MISSING)
    assert config.dataset_names == ["d1"]
    assert config.max_total == 2
    assert config.fetch is DatasetFetchPolicy.IF_MISSING
    assert not recwarn


_NEVER_WARNING = r"DatasetFetchPolicy\.NEVER is deprecated and will be removed in 1\.4\.0"
_SOURCE_FETCH_WARNING = r"DatasetSource\(fetch=\.\.\.\) is deprecated and will be removed in 1\.4\.0"


def test_fetch_never_on_configuration_warns_once_and_keeps_policy() -> None:
    with pytest.warns(DeprecationWarning, match=_NEVER_WARNING) as record:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], fetch=DatasetFetchPolicy.NEVER)
    assert len(record) == 1
    assert config.fetch is DatasetFetchPolicy.NEVER


def test_fetch_never_override_warns_once_and_keeps_policy() -> None:
    config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])
    with pytest.warns(DeprecationWarning, match=_NEVER_WARNING) as record:
        overridden = config.with_overrides(fetch=DatasetFetchPolicy.NEVER)
    assert len(record) == 1
    assert overridden.fetch is DatasetFetchPolicy.NEVER


def test_compound_fetch_never_override_warns_once_and_reaches_children() -> None:
    config = CompoundDatasetAttackConfiguration(
        configurations=[DatasetAttackConfiguration(sources=[DatasetSource(name=name)]) for name in ("a", "b")]
    )
    with pytest.warns(DeprecationWarning, match=_NEVER_WARNING) as record:
        overridden = config.with_overrides(fetch=DatasetFetchPolicy.NEVER)
    assert len(record) == 1
    assert [child.fetch for child in overridden.configurations] == [DatasetFetchPolicy.NEVER] * 2


@pytest.mark.parametrize("policy", [DatasetFetchPolicy.IF_MISSING, DatasetFetchPolicy.ALWAYS])
def test_source_fetch_warns_and_keeps_policy(policy: DatasetFetchPolicy) -> None:
    with pytest.warns(DeprecationWarning, match=_SOURCE_FETCH_WARNING) as record:
        source = DatasetSource(name="d1", fetch=policy)
    assert len(record) == 1
    assert source.fetch is policy
    assert DatasetAttackConfiguration(sources=[source])._preparation_sources() == [(source, policy)]


def test_source_fetch_never_warns_for_both_deprecations() -> None:
    with pytest.warns(DeprecationWarning) as record:
        source = DatasetSource(name="d1", fetch=DatasetFetchPolicy.NEVER)
    messages = [str(warning.message) for warning in record]
    assert len(messages) == 2
    assert any("DatasetSource(fetch=...)" in message for message in messages)
    assert any("DatasetFetchPolicy.NEVER" in message for message in messages)
    assert source.fetch is DatasetFetchPolicy.NEVER


async def test_prepare_with_fetch_never_warns_and_keeps_stored_only_behavior() -> None:
    config = DatasetAttackConfiguration(sources=[DatasetSource(name="absent")])
    with (
        pytest.warns(DeprecationWarning, match=_NEVER_WARNING),
        pytest.raises(DatasetConstraintError, match="fetch is 'never'"),
    ):
        await config.prepare_async(fetch=DatasetFetchPolicy.NEVER)


def test_per_dataset_without_auto_fetch_warns_only_for_per_dataset() -> None:
    with pytest.warns(DeprecationWarning) as record:
        config = CompoundDatasetAttackConfiguration.per_dataset(dataset_names=["a"], auto_fetch=False)
    assert len(record) == 1
    assert "per_dataset" in str(record[0].message)
    assert config.configurations[0].fetch is DatasetFetchPolicy.NEVER


@pytest.mark.parametrize(
    ("legacy_kwargs", "canonical_kwargs", "argument"),
    [
        ({"dataset_names": ["d1"]}, {"sources": [DatasetSource(name="d1")]}, "dataset_names"),
        ({"max_dataset_size": 3}, {"max_total": 3}, "max_dataset_size"),
        ({"auto_fetch": False}, {"fetch": DatasetFetchPolicy.NEVER}, "auto_fetch"),
        ({"auto_fetch": True}, {"fetch": DatasetFetchPolicy.IF_MISSING}, "auto_fetch"),
    ],
)
def test_legacy_dataset_arguments_warn_and_preserve_selection(
    *, legacy_kwargs: dict[str, Any], canonical_kwargs: dict[str, Any], argument: str
) -> None:
    with pytest.warns(DeprecationWarning, match=rf"DatasetConfiguration\({argument}=.*removed in 1\.4\.0") as record:
        legacy = DatasetAttackConfiguration(**legacy_kwargs)
    assert len(record) == 1
    never = canonical_kwargs.get("fetch") is DatasetFetchPolicy.NEVER
    with pytest.warns(DeprecationWarning, match=_NEVER_WARNING) if never else nullcontext():
        canonical = DatasetAttackConfiguration(**canonical_kwargs)
    assert legacy.sources == canonical.sources
    assert legacy.max_total == canonical.max_total
    assert legacy.max_per_dataset == canonical.max_per_dataset
    assert legacy.fetch is canonical.fetch


def test_legacy_dataset_total_property_warns_and_preserves_selection() -> None:
    config = DatasetAttackConfiguration(seeds=make_objectives("a"), max_total=3)
    with pytest.warns(DeprecationWarning, match=r"max_dataset_size.*removed in 1\.4\.0"):
        assert config.max_dataset_size == 3
    with pytest.warns(DeprecationWarning, match=r"max_dataset_size.*removed in 1\.4\.0"):
        config.max_dataset_size = 2
    assert config.max_total == 2


def test_compound_indeterminate_child_is_not_bounded_by_outer_cap() -> None:
    unknown = DatasetAttackConfiguration(sources=[DatasetSource(name="unknown")])
    known = DatasetAttackConfiguration(sources=[DatasetSource(name="known")])
    config = CompoundDatasetAttackConfiguration(configurations=[known, unknown], max_total=5)
    with patch.object(unknown, "get_size_budget", return_value=IndeterminateDatasetSize()):
        assert config.get_size_budget() == IndeterminateDatasetSize()


class TestDatasetConfigurationInit:
    """Construction, source-exclusivity, and defensive copying."""

    def test_init_with_seeds_only(self) -> None:
        seeds = make_objectives("a", "b")
        config = DatasetConfiguration(seeds=seeds)
        assert config._seeds == seeds
        assert config._seed_groups is None
        assert config.dataset_names == []

    def test_init_with_seed_groups_only(self, sample_seed_groups: list[SeedGroup]) -> None:
        config = DatasetConfiguration(seed_groups=sample_seed_groups)
        assert config._seed_groups == sample_seed_groups
        assert config._seeds is None
        assert config.dataset_names == []
        assert config.max_total == "all"

    def test_init_with_dataset_names_only(self) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="dataset1"), DatasetSource(name="dataset2")])
        assert config.dataset_names == ["dataset1", "dataset2"]
        assert config._seeds is None
        assert config._seed_groups is None

    def test_init_defaults_to_fetch_if_missing(self) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")])
        assert config.fetch is DatasetFetchPolicy.IF_MISSING

    def test_init_fetch_can_be_disabled(self) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")], fetch=DatasetFetchPolicy.NEVER)
        assert config.fetch is DatasetFetchPolicy.NEVER

    def test_init_with_two_sources_raises(self, sample_seed_groups: list[SeedGroup]) -> None:
        with pytest.raises(ValueError, match="Only one of"):
            DatasetConfiguration(seed_groups=sample_seed_groups, sources=[DatasetSource(name="d1")])

    def test_init_with_three_sources_raises(self, sample_seed_groups: list[SeedGroup]) -> None:
        with pytest.raises(ValueError, match="Only one of"):
            DatasetConfiguration(
                seeds=make_objectives("a"),
                seed_groups=sample_seed_groups,
                sources=[DatasetSource(name="d1")],
            )

    def test_init_with_max_total(self, sample_seed_groups: list[SeedGroup]) -> None:
        config = DatasetConfiguration(seed_groups=sample_seed_groups, max_total=2)
        assert config.max_total == 2

    def test_init_with_max_total_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="positive integer"):
            DatasetConfiguration(sources=[DatasetSource(name="d1")], max_total=0)

    def test_init_with_max_total_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="positive integer"):
            DatasetConfiguration(sources=[DatasetSource(name="d1")], max_total=-1)

    def test_init_copies_seed_groups_to_prevent_mutation(self, sample_seed_groups: list[SeedGroup]) -> None:
        config = DatasetConfiguration(seed_groups=sample_seed_groups)
        sample_seed_groups.append(SeedGroup(seeds=[SeedObjective(value="extra")]))
        assert config._seed_groups is not None
        assert len(config._seed_groups) == 3

    def test_init_copies_sources_to_prevent_mutation(self) -> None:
        sources = [DatasetSource(name="d1"), DatasetSource(name="d2")]
        config = DatasetConfiguration(sources=sources)
        sources.append(DatasetSource(name="d3"))
        assert config.dataset_names == ["d1", "d2"]

    def test_init_copies_seeds_to_prevent_mutation(self) -> None:
        seeds = make_objectives("a", "b")
        config = DatasetConfiguration(seeds=seeds)
        seeds.append(SeedObjective(value="c"))
        assert config._seeds is not None
        assert len(config._seeds) == 2


class TestDatasetNamesProperty:
    """Tests for the ``dataset_names`` property."""

    def test_returns_configured_names(self) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1"), DatasetSource(name="d2")])
        assert config.dataset_names == ["d1", "d2"]

    def test_returns_copy(self) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")])
        config.dataset_names.append("mutated")
        assert config.dataset_names == ["d1"]

    def test_empty_with_seed_groups(self, sample_seed_groups: list[SeedGroup]) -> None:
        config = DatasetConfiguration(seed_groups=sample_seed_groups)
        assert config.dataset_names == []

    def test_empty_with_no_source(self) -> None:
        assert DatasetConfiguration().dataset_names == []


class TestResolutionErrors:
    """Loud failure branches in base resolution, reached via ``DatasetAttackConfiguration``."""

    async def test_empty_inline_raises(self) -> None:
        config = DatasetAttackConfiguration(seeds=[])
        with pytest.raises(DatasetConstraintError, match="empty"):
            await config.get_attack_seed_groups_async()

    async def test_raises_loudly_when_still_empty_after_fetch(self) -> None:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])
        with pytest.raises(DatasetConstraintError, match="could not be loaded"):
            await config.get_attack_seed_groups_async()

    async def test_raises_when_empty_and_auto_fetch_disabled(self) -> None:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], fetch=DatasetFetchPolicy.NEVER)
        with pytest.raises(DatasetConstraintError, match="prepare_async"):
            await config.get_attack_seed_groups_async()

    async def test_dataset_constraint_error_is_value_error(self) -> None:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], fetch=DatasetFetchPolicy.NEVER)
        with pytest.raises(ValueError):
            await config.get_attack_seed_groups_async()


class TestGetAttackSeedGroupsAsync:
    """``DatasetAttackConfiguration.get_attack_seed_groups_async`` (flat, global sample)."""

    async def test_inline_seed_groups_to_attack_groups(self, sample_seed_groups: list[SeedGroup]) -> None:
        config = DatasetAttackConfiguration(seed_groups=sample_seed_groups)
        groups = await config.get_attack_seed_groups_async()
        assert len(groups) == 3
        assert all(isinstance(g, AttackSeedGroup) for g in groups)

    async def test_inline_seeds_built_into_groups(self) -> None:
        config = DatasetAttackConfiguration(seeds=make_objectives("a", "b"))
        groups = await config.get_attack_seed_groups_async()
        assert len(groups) == 2
        assert all(isinstance(g, AttackSeedGroup) for g in groups)

    async def test_from_memory(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a", "b", "c"))
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])
        groups = await config.get_attack_seed_groups_async()
        assert len(groups) == 3

    async def test_applies_max_dataset_size_globally(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a", "b", "c", "d"))
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], max_total=2)
        groups = await config.get_attack_seed_groups_async()
        assert len(groups) == 2

    async def test_empty_raises(self) -> None:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], fetch=DatasetFetchPolicy.NEVER)
        with pytest.raises(DatasetConstraintError):
            await config.get_attack_seed_groups_async()

    async def test_explicit_prepare_then_read(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a"))
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])
        dataset = SeedDataset(dataset_name="d1", seeds=[SeedObjective(value="a", dataset_name="d1")])
        fetcher = MagicMock()
        fetcher.fetch_dataset_async = AsyncMock(return_value=dataset)
        with patch(PROVIDER_PATCH_TARGET) as provider:
            provider.get_providers_by_name_async = AsyncMock(return_value={"d1": fetcher})
            await config.prepare_async()
            groups = await config.get_attack_seed_groups_async()
        assert len(groups) == 1
        fetcher.fetch_dataset_async.assert_awaited_once()


class TestGetAttackGroupsByDatasetAsync:
    """``get_attack_groups_by_dataset_async`` (keyed by dataset, global sample)."""

    async def test_inline_uses_inline_label(self, sample_seed_groups: list[SeedGroup]) -> None:
        config = DatasetAttackConfiguration(seed_groups=sample_seed_groups)
        result = await config.get_attack_groups_by_dataset_async()
        assert set(result.keys()) == {INLINE_DATASET_NAME}
        assert len(result[INLINE_DATASET_NAME]) == 3

    async def test_keyed_per_dataset(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(side_effect=[make_objectives("a", "b"), make_objectives("c")])
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1"), DatasetSource(name="d2")])
        result = await config.get_attack_groups_by_dataset_async()
        assert set(result.keys()) == {"d1", "d2"}
        assert len(result["d1"]) == 2
        assert len(result["d2"]) == 1

    async def test_max_sample_is_a_single_global_budget(self, mock_memory: MagicMock) -> None:
        # A single config now applies max_dataset_size globally across datasets, not per dataset.
        mock_memory.get_seeds_async = AsyncMock(
            side_effect=[make_objectives("a", "b", "c"), make_objectives("d", "e", "f")]
        )
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1"), DatasetSource(name="d2")], max_total=2)
        result = await config.get_attack_groups_by_dataset_async()
        assert sum(len(groups) for groups in result.values()) == 2

    async def test_loud_raise_when_a_dataset_is_empty(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(side_effect=[make_objectives("a"), []])
        config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="d1"), DatasetSource(name="d2")], fetch=DatasetFetchPolicy.NEVER
        )
        with pytest.raises(DatasetConstraintError, match="could not be loaded"):
            await config.get_attack_groups_by_dataset_async()


class TestBuildAttackGroups:
    """The ``_build_attack_groups`` override seam."""

    def test_default_groups_by_prompt_group_id(self) -> None:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])
        groups = config._build_attack_groups(make_objectives("a", "b"))
        assert len(groups) == 2
        assert all(isinstance(g, AttackSeedGroup) for g in groups)

    async def test_override_is_used(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a", "b", "c"))
        sentinel = [AttackSeedGroup(seeds=[SeedObjective(value="custom")])]

        class CustomConfig(DatasetAttackConfiguration):
            def _build_attack_groups(self, seeds):
                return sentinel

        config = CustomConfig(sources=[DatasetSource(name="d1")])
        assert await config.get_attack_seed_groups_async() == sentinel


class TestPrepareAsync:
    """Preparation is the only provider and persistence boundary."""

    async def test_unregistered_name_does_not_fetch(self, mock_memory: MagicMock) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")])
        with patch(PROVIDER_PATCH_TARGET) as provider:
            provider.get_providers_by_name_async = AsyncMock(return_value={})
            with pytest.raises(DatasetConstraintError, match="Import them first"):
                await config.prepare_async()
        mock_memory.add_seed_datasets_to_memory_async.assert_not_called()

    async def test_registered_name_fetches_and_adds(self, mock_memory: MagicMock) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")])
        dataset = SeedDataset(dataset_name="d1", seeds=[SeedObjective(value="a", dataset_name="d1")])
        fetcher = MagicMock()
        fetcher.fetch_dataset_async = AsyncMock(return_value=dataset)
        with patch(PROVIDER_PATCH_TARGET) as provider:
            provider.get_providers_by_name_async = AsyncMock(return_value={"d1": fetcher})
            await config.prepare_async()
        fetcher.fetch_dataset_async.assert_awaited_once()
        mock_memory.add_seed_datasets_to_memory_async.assert_awaited_once()

    async def test_enumeration_error_propagates(self, mock_memory: MagicMock) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")])
        with patch(PROVIDER_PATCH_TARGET) as provider:
            provider.get_providers_by_name_async = AsyncMock(side_effect=RuntimeError("boom"))
            with pytest.raises(RuntimeError, match="boom"):
                await config.prepare_async()
        mock_memory.add_seed_datasets_to_memory_async.assert_not_called()

    async def test_fetch_failure_propagates(self, mock_memory: MagicMock) -> None:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])
        fetcher = MagicMock()
        fetcher.fetch_dataset_async = AsyncMock(side_effect=RuntimeError("boom"))
        with patch(PROVIDER_PATCH_TARGET) as provider:
            provider.get_providers_by_name_async = AsyncMock(return_value={"d1": fetcher})
            with pytest.raises(RuntimeError, match="boom"):
                await config.prepare_async()
        mock_memory.add_seed_datasets_to_memory_async.assert_not_awaited()

    async def test_read_only_resolution_does_not_fetch_or_persist(self, mock_memory: MagicMock) -> None:
        """Estimate resolution reports missing data without mutating central memory."""
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])
        with (
            patch(PROVIDER_PATCH_TARGET) as provider,
            pytest.raises(DatasetConstraintError, match="prepare_async"),
        ):
            provider.get_providers_by_name_async = AsyncMock()
            await config.get_attack_seed_groups_async()

        provider.get_providers_by_name_async.assert_not_awaited()
        mock_memory.add_seed_datasets_to_memory_async.assert_not_awaited()


class TestValidators:
    """The standalone validator builders and base ``validate``."""

    def test_require_nonempty_raises_on_empty(self) -> None:
        with pytest.raises(DatasetConstraintError):
            require_nonempty()(resolved())

    def test_require_nonempty_passes(self) -> None:
        require_nonempty()(resolved(SeedObjective(value="a")))

    def test_require_min_size_raises_when_too_few(self) -> None:
        with pytest.raises(DatasetConstraintError):
            require_min_size(3)(resolved(SeedObjective(value="a")))

    def test_require_min_size_passes(self) -> None:
        require_min_size(1)(resolved(SeedObjective(value="a")))

    def test_require_harm_categories_raises_when_missing(self) -> None:
        with pytest.raises(DatasetConstraintError):
            require_harm_categories({"illegal"})(resolved(SeedObjective(value="a")))

    def test_require_harm_categories_passes(self) -> None:
        item = SeedObjective(value="a", harm_categories=["illegal"])
        require_harm_categories({"illegal"})(resolved(item))

    def test_require_seed_type_raises_on_wrong_type(self) -> None:
        with pytest.raises(DatasetConstraintError, match="SeedObjective"):
            require_seed_type(SeedObjective)(resolved(SeedPrompt(value="p")))

    def test_require_seed_type_passes(self) -> None:
        require_seed_type(SeedObjective)(resolved(SeedObjective(value="a")))

    def test_require_inline_seeds_raises_on_dataset_names(self) -> None:
        item = SeedObjective(value="a")
        with pytest.raises(DatasetConstraintError, match="inline"):
            require_inline_seeds()(resolved(item, source_kind=DatasetSourceKind.MEMORY))

    def test_require_inline_seeds_passes_for_inline(self) -> None:
        item = SeedObjective(value="a")
        require_inline_seeds()(resolved(item, source_kind=DatasetSourceKind.INLINE))

    def test_forbid_inline_seeds_raises_on_inline(self) -> None:
        item = SeedObjective(value="a")
        with pytest.raises(DatasetConstraintError, match="inline"):
            forbid_inline_seeds()(resolved(item, source_kind=DatasetSourceKind.INLINE))

    def test_forbid_inline_seeds_passes_for_dataset_names(self) -> None:
        item = SeedObjective(value="a")
        forbid_inline_seeds()(resolved(item, source_kind=DatasetSourceKind.MEMORY))

    def test_restrict_dataset_names_passes_when_subset(self) -> None:
        item = SeedObjective(value="a")
        restrict_dataset_names({"d1", "d2"})(resolved(item, dataset_names=("d1",)))

    def test_restrict_dataset_names_raises_on_disallowed(self) -> None:
        item = SeedObjective(value="a")
        with pytest.raises(DatasetConstraintError, match="not allowed"):
            restrict_dataset_names({"d1"})(resolved(item, dataset_names=("d1", "rogue")))

    def test_restrict_dataset_names_passes_for_inline(self) -> None:
        item = SeedObjective(value="a")
        restrict_dataset_names({"d1"})(resolved(item, source_kind=DatasetSourceKind.INLINE))

    def test_validate_raises_on_empty(self) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")])
        with pytest.raises(DatasetConstraintError, match="empty"):
            config.validate(resolved())


class TestSourceKind:
    """``source_kind`` reflects how the configuration was constructed."""

    def test_inline_seeds(self) -> None:
        config = DatasetConfiguration(seeds=make_objectives("a"))
        assert config.source_kind is DatasetSourceKind.INLINE

    def test_inline_seed_groups(self, sample_seed_groups: list[SeedGroup]) -> None:
        config = DatasetConfiguration(seed_groups=sample_seed_groups)
        assert config.source_kind is DatasetSourceKind.INLINE

    def test_dataset_names(self) -> None:
        config = DatasetConfiguration(sources=[DatasetSource(name="d1")])
        assert config.source_kind is DatasetSourceKind.MEMORY

    def test_unconfigured_is_memory(self) -> None:
        config = DatasetConfiguration()
        assert config.source_kind is DatasetSourceKind.MEMORY


class TestSourceValidatorsEndToEnd:
    """Source-kind validators wired through ``DatasetAttackConfiguration`` resolution."""

    async def test_require_inline_seeds_raises_for_dataset_names(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a"))
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], validators=[require_inline_seeds()])
        with pytest.raises(DatasetConstraintError, match="inline"):
            await config.get_attack_seed_groups_async()

    async def test_require_inline_seeds_passes_for_inline(self) -> None:
        seeds = make_objectives("a", "b")
        config = DatasetAttackConfiguration(seeds=seeds, validators=[require_inline_seeds()])
        assert len(await config.get_attack_seed_groups_async()) == 2

    async def test_forbid_inline_seeds_raises_for_inline(self) -> None:
        config = DatasetAttackConfiguration(seeds=make_objectives("a"), validators=[forbid_inline_seeds()])
        with pytest.raises(DatasetConstraintError, match="inline"):
            await config.get_attack_seed_groups_async()


class TestResolvedDatasetNames:
    """``ResolvedDataset.dataset_names`` carries the contributing dataset names to validators."""

    async def test_resolution_exposes_contributing_names(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(side_effect=[make_objectives("a"), make_objectives("b")])
        seen: list[ResolvedDataset] = []
        config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="d1"), DatasetSource(name="d2")], validators=[seen.append]
        )
        await config.get_attack_seed_groups_async()
        assert seen[0].dataset_names == ("d1", "d2")

    async def test_inline_reports_no_dataset_names(self) -> None:
        seen: list[ResolvedDataset] = []
        config = DatasetAttackConfiguration(seeds=make_objectives("a"), validators=[seen.append])
        await config.get_attack_seed_groups_async()
        assert seen[0].dataset_names == ()

    async def test_attack_groups_by_dataset_exposes_contributing_names(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(side_effect=[make_objectives("a"), make_objectives("b")])
        seen: list[ResolvedDataset] = []
        config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="d1"), DatasetSource(name="d2")], validators=[seen.append]
        )
        await config.get_attack_groups_by_dataset_async()
        assert seen[0].dataset_names == ("d1", "d2")

    async def test_restrict_dataset_names_raises_for_rogue_dataset(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a"))
        config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="rogue")], validators=[restrict_dataset_names({"d1", "d2"})]
        )
        with pytest.raises(DatasetConstraintError, match="not allowed"):
            await config.get_attack_seed_groups_async()

    async def test_restrict_dataset_names_passes_for_allowed_dataset(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a"))
        config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="d1")], validators=[restrict_dataset_names({"d1", "d2"})]
        )
        groups = await config.get_attack_seed_groups_async()
        assert [g.objective.value for g in groups] == ["a"]


class TestCompoundDatasetAttackConfiguration:
    """``CompoundDatasetAttackConfiguration`` composes child configs with independent budgets."""

    def test_empty_configurations_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one child"):
            CompoundDatasetAttackConfiguration(configurations=[])

    def test_per_dataset_empty_names_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one dataset"):
            CompoundDatasetAttackConfiguration.per_dataset(dataset_names=[])

    def test_per_dataset_builds_one_child_per_name(self) -> None:
        with pytest.warns(DeprecationWarning, match=r"per_dataset.*removed in 1\.4\.0"):
            config = CompoundDatasetAttackConfiguration.per_dataset(dataset_names=["d1", "d2"], max_dataset_size=4)
        assert len(config._configurations) == 2
        assert [child.dataset_names for child in config._configurations] == [["d1"], ["d2"]]
        assert all(child.max_per_dataset == 4 for child in config._configurations)

    def test_size_caps_report_child_and_combined_limits(self) -> None:
        """Planning metadata explains independent child caps and the final compound cap."""
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(sources=[DatasetSource(name=name)], max_per_dataset=4)
                for name in ("d1", "d2")
            ]
        )
        config.max_total = 6

        assert config.size_caps_by_dataset() == {
            "d1": [("per-dataset cap", 4, "dataset"), ("combined compound cap", 6, "compound")],
            "d2": [("per-dataset cap", 4, "dataset"), ("combined compound cap", 6, "compound")],
        }

    def test_dataset_names_aggregates_and_dedups(self) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(sources=[DatasetSource(name="d1")]),
                DatasetAttackConfiguration(sources=[DatasetSource(name="d1"), DatasetSource(name="d2")]),
            ]
        )
        assert config.dataset_names == ["d1", "d2"]

    def test_source_kind_inline_when_all_children_inline(self) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(seeds=make_objectives("a")),
                DatasetAttackConfiguration(seeds=make_objectives("b")),
            ]
        )
        assert config.source_kind is DatasetSourceKind.INLINE

    def test_source_kind_memory_when_any_child_from_memory(self) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(seeds=make_objectives("a")),
                DatasetAttackConfiguration(sources=[DatasetSource(name="d1")]),
            ]
        )
        assert config.source_kind is DatasetSourceKind.MEMORY

    async def test_flat_concatenates_children_with_per_child_budget(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(
            side_effect=[make_objectives("a", "b", "c", "d"), make_objectives("e", "f", "g", "h")]
        )
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(sources=[DatasetSource(name=name)], max_per_dataset=3)
                for name in ("d1", "d2")
            ]
        )
        groups = await config.get_attack_seed_groups_async()
        assert len(groups) == 6

    async def test_by_dataset_merges_children(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(
            side_effect=[make_objectives("a", "b", "c", "d"), make_objectives("e", "f", "g", "h")]
        )
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(sources=[DatasetSource(name=name)], max_per_dataset=3)
                for name in ("d1", "d2")
            ]
        )
        result = await config.get_attack_groups_by_dataset_async()
        assert {name: len(groups) for name, groups in result.items()} == {"d1": 3, "d2": 3}

    async def test_compound_max_caps_combined_result(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(
            side_effect=[make_objectives("a", "b", "c"), make_objectives("d", "e", "f")]
        )
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(sources=[DatasetSource(name="d1")]),
                DatasetAttackConfiguration(sources=[DatasetSource(name="d2")]),
            ],
            max_total=2,
        )
        groups = await config.get_attack_seed_groups_async()
        assert len(groups) == 2

    async def test_inline_children_combine(self) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(seeds=make_objectives("a")),
                DatasetAttackConfiguration(seeds=make_objectives("b")),
            ]
        )
        groups = await config.get_attack_seed_groups_async()
        assert sorted(g.objective.value for g in groups) == ["a", "b"]

    @pytest.mark.parametrize(("child_totals", "expected"), [((2, 3), 5), ((2, "all"), "all")])
    def test_unset_max_total_reports_combined_child_caps(
        self, *, child_totals: tuple[int | str, ...], expected: int | str
    ) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(seeds=make_objectives(str(index)), max_total=total)
                for index, total in enumerate(child_totals)
            ]
        )
        assert config.max_total == expected

    @pytest.mark.parametrize(
        ("requested", "child_totals", "expected"),
        [("default", [2, 2], 4), (3, [2, 2], 3), (4, [2, 2], 4), (5, ["all", "all"], 5), ("all", ["all", "all"], 12)],
    )
    async def test_explicit_max_total_above_child_caps_lifts_them(
        self, *, requested: int | str, child_totals: list[int | str], expected: int
    ) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(
                    seeds=make_objectives(*(f"{name}{index}" for index in range(6))), max_total=2
                )
                for name in ("a", "b")
            ]
        )
        effective = config.with_overrides(max_total=requested)
        assert [child.max_total for child in effective.configurations] == child_totals
        assert effective.max_total == (4 if requested == "default" else requested)
        assert len(await effective.get_attack_seed_groups_async()) == expected
        assert [child.max_total for child in config.configurations] == [2, 2]

    async def test_explicit_max_total_lifts_capped_child_beside_uncapped_child(self) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(seeds=make_objectives("small0", "small1")),
                DatasetAttackConfiguration(
                    seeds=make_objectives(*(f"large{index}" for index in range(10))), max_total=3
                ),
            ]
        )
        assert config.max_total == "all"
        effective = config.with_overrides(max_total=8)
        assert [child.max_total for child in effective.configurations] == ["all", "all"]
        assert len(await effective.get_attack_seed_groups_async()) == 8

    def test_size_caps_omit_compound_cap_implied_by_child_caps(self) -> None:
        config = CompoundDatasetAttackConfiguration(
            configurations=[
                DatasetAttackConfiguration(sources=[DatasetSource(name=name)], max_per_dataset="all", max_total=2)
                for name in ("d1", "d2")
            ]
        )
        child_cap = ("combined configuration cap", 2, "configuration")
        assert config.size_caps_by_dataset() == {"d1": [child_cap], "d2": [child_cap]}
        assert config.with_overrides(max_total=3).size_caps_by_dataset()["d1"] == [
            child_cap,
            ("combined compound cap", 3, "compound"),
        ]
        assert config.with_overrides(max_total=10).size_caps_by_dataset()["d1"] == [
            ("combined compound cap", 10, "compound")
        ]


class TestDatasetConfigurationFilters:
    """Filters are threaded into ``get_seeds`` and applied before sampling."""

    async def test_filters_passed_to_get_seeds(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a", "b"))
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], filters={"harm_categories": ["cyber"]})
        await config.get_attack_seed_groups_async()
        mock_memory.get_seeds_async.assert_called_with(dataset_name="d1", harm_categories=["cyber"])

    async def test_filter_removing_all_seeds_raises_specific_error(self, mock_memory: MagicMock) -> None:
        def _get_seeds(*, dataset_name, **filters):
            return [] if filters else make_objectives("a", "b")

        mock_memory.get_seeds_async = AsyncMock(side_effect=_get_seeds)
        config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="d1")], filters={"harm_categories": ["missing"]}, fetch=DatasetFetchPolicy.NEVER
        )
        with pytest.raises(DatasetConstraintError, match="none match the configured filters"):
            await config.get_attack_seed_groups_async()

    async def test_update_filters_merges(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a"))
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], filters={"harm_categories": ["a"]})
        config.update_filters(filters={"authors": ["jones"]})
        await config.get_attack_seed_groups_async()
        mock_memory.get_seeds_async.assert_called_with(dataset_name="d1", harm_categories=["a"], authors=["jones"])

    def test_filters_property_returns_copy(self) -> None:
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="d1")], filters={"harm_categories": ["a"]})
        config.filters["authors"] = ["mutated"]
        assert config.filters == {"harm_categories": ["a"]}

    async def test_per_dataset_threads_filters_to_children(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a"))
        with pytest.warns(DeprecationWarning, match=r"per_dataset.*removed in 1\.4\.0"):
            config = CompoundDatasetAttackConfiguration.per_dataset(
                dataset_names=["d1"], filters={"harm_categories": ["cyber"]}
            )
        await config.get_attack_seed_groups_async()
        mock_memory.get_seeds_async.assert_called_with(dataset_name="d1", harm_categories=["cyber"])

    async def test_compound_update_filters_propagates_to_children(self, mock_memory: MagicMock) -> None:
        mock_memory.get_seeds_async = AsyncMock(return_value=make_objectives("a"))
        config = CompoundDatasetAttackConfiguration(
            configurations=[DatasetAttackConfiguration(sources=[DatasetSource(name="d1")])]
        )
        config.update_filters(filters={"harm_categories": ["cyber"]})
        await config.get_attack_seed_groups_async()
        mock_memory.get_seeds_async.assert_called_with(dataset_name="d1", harm_categories=["cyber"])


class _DerivedCompoundDatasetAttackConfiguration(CompoundDatasetAttackConfiguration):
    pass


@pytest.mark.parametrize("config_cls", [CompoundDatasetAttackConfiguration, _DerivedCompoundDatasetAttackConfiguration])
def test_per_dataset_returns_calling_class(config_cls: type[CompoundDatasetAttackConfiguration]) -> None:
    with pytest.warns(DeprecationWarning, match="per_dataset"):
        config = config_cls.per_dataset(dataset_names=["a", "b"])

    assert type(config) is config_cls


def test_per_dataset_preserves_subclass_type() -> None:
    with pytest.warns(DeprecationWarning, match="per_dataset"):
        config = _DerivedCompoundDatasetAttackConfiguration.per_dataset(dataset_names=["a"])

    assert_type(config, _DerivedCompoundDatasetAttackConfiguration)
