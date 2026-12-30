# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Reusable matrix builder for scenario atomic attacks.

``MatrixAtomicAttackBuilder`` turns a technique × dataset (× optional adversarial
target) grid into a flat list of ``AtomicAttack`` instances. It centralizes the
seed-technique compatibility filtering, ``factory.create`` wiring, ``AtomicAttack``
construction, and baseline emission for scenarios whose attacks form such a
cross-product.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, cast

from pyrit.common import print_deprecation_message
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeFactor,
    SeedGroupRequirements,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
from pyrit.scenario.attack_techniques.attack_technique import AttackTechnique
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    TechniqueRequirements,
    check_scorer_compatibility,
    check_target_compatibility,
    filter_seed_groups,
)
from pyrit.scenario.attack_techniques.technique_resolution import (
    TechniqueResolutionError,
    resolve_technique_factories,
)
from pyrit.score import (
    CompatibleScorers,
    NoCompatibleScorerError,
    ScorerRequirements,
    ScorerSelection,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pyrit.converter import Converter
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import Scorer, TrueFalseScorer

logger = logging.getLogger(__name__)

__all__ = [
    "MatrixAtomicAttackBuilder",
    "MatrixCombo",
    "TechniqueResolutionError",
    "build_baseline_atomic_attack",
    "build_baseline_atomic_attacks",
    "build_matrix_atomic_attacks_async",
    "estimate_matrix_atomic_attacks",
    "filter_compatible_seed_groups",
    "filter_technique_seed_groups",
    "resolve_technique_factories",
    "split_seed_groups",
]


@dataclass(frozen=True)
class MatrixCombo:
    """
    One cell of the build matrix, passed to the ``name_fn``/``display_group_fn`` callbacks.

    Attributes:
        technique_name (str): The technique (technique enum value) for this cell.
        dataset_name (str): The dataset key from ``DatasetAttackConfiguration.get_attack_groups_by_dataset_async()``.
        target_name (str | None): The adversarial-target registry name when an
            adversarial-target axis is in play, else ``None``.
    """

    technique_name: str
    dataset_name: str
    target_name: str | None = None


def _default_atomic_attack_name(combo: MatrixCombo) -> str:
    """
    Default ``atomic_attack_name`` builder; target-aware so names stay unique.

    Args:
        combo (MatrixCombo): The matrix cell being named.

    Returns:
        str: The atomic attack name for the cell.
    """
    if combo.target_name is None:
        return f"{combo.technique_name}_{combo.dataset_name}"
    return f"{combo.technique_name}__{combo.target_name}_{combo.dataset_name}"


def _default_display_group(combo: MatrixCombo) -> str:
    """
    Build the default display group: aggregate results by technique.

    Args:
        combo (MatrixCombo): The matrix cell being grouped.

    Returns:
        str: The display group for the cell.
    """
    return combo.technique_name


def _unique_group_name(*, name: str, occurrences: Counter[str]) -> str:
    """
    Give repeated, behaviorally identical groups separate execution names.

    Returns:
        str: The name, with an occurrence suffix when needed.
    """
    occurrences[name] += 1
    return name if occurrences[name] == 1 else f"{name}__{occurrences[name]}"


def build_baseline_atomic_attack(
    *,
    objective_target: PromptTarget,
    objective_scorer: Scorer,
    seed_groups: list[AttackSeedGroup],
    memory_labels: dict[str, str] | None = None,
    atomic_attack_name: str = "baseline",
    display_group: str | None = None,
    objective_scorer_selection: ScorerSelection | None = None,
    objective_only: bool = False,
) -> AtomicAttack:
    """
    Build a baseline ``AtomicAttack`` that sends each seed group without a technique.

    The baseline is a plain ``PromptSendingAttack`` used as a comparison point against
    a scenario's technique attacks. Pass the *same* ``seed_groups`` used to build the
    technique attacks so both populations match — re-resolving under ``max_dataset_size``
    would draw a fresh random sample and diverge from the technique population.

    Args:
        objective_target (PromptTarget): The target to attack.
        objective_scorer (Scorer): The scorer used to evaluate the baseline.
        seed_groups (list[AttackSeedGroup]): Seed groups to attack. Sent as stored unless
            ``objective_only`` is set.
        memory_labels (dict[str, str] | None): Labels applied to the baseline's prompts.
        atomic_attack_name (str): Name for the baseline. Defaults to ``"baseline"``; scenarios
            with multiple scored populations pass e.g. ``"<group>_baseline"``.
        display_group (str | None): Report grouping for the baseline. Defaults to ``None`` so it
            groups on its own; pass a technique cell's ``display_group`` to roll the baseline up
            with that population.
        objective_scorer_selection (ScorerSelection | None): The pool selection of the attack
            population this baseline compares against, for pool runs.
        objective_only (bool): Send only each group's objective, for groups whose stored prompts carry the
            attack. The baseline keeps the original groups, so its results still pair with the attack's.

    Returns:
        AtomicAttack: The baseline atomic attack.
    """
    attack = PromptSendingAttack(
        objective_target=objective_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=cast("TrueFalseScorer", objective_scorer)),
    )
    return AtomicAttack(
        atomic_attack_name=atomic_attack_name,
        attack_technique=AttackTechnique(
            attack=attack,
            requirements=TechniqueRequirements(
                seed_group=SeedGroupRequirements(objective_only=objective_only, try_adapt=objective_only)
            ),
        ),
        seed_groups=seed_groups,
        memory_labels=memory_labels or {},
        display_group=display_group,
        group_kind=ScenarioRunPlanGroupKind.BASELINE,
        objective_scorer_selection=objective_scorer_selection,
    )


def build_baseline_atomic_attacks(
    *,
    objective_target: PromptTarget,
    objective_scorer: Scorer,
    seed_groups: list[AttackSeedGroup],
    memory_labels: dict[str, str] | None = None,
    name: str = "baseline",
    objective_scorer_selection: ScorerSelection | None = None,
    display_group: str | None = None,
    objective_only: bool = False,
) -> list[AtomicAttack]:
    """
    Build baseline units without collapsing repeated objectives.

    Seed groups with a simulated conversation run apart from the others, as in ``split_seed_groups``.

    Args:
        objective_target (PromptTarget): The target to attack.
        objective_scorer (Scorer): The scorer used to evaluate the baseline.
        seed_groups (list[AttackSeedGroup]): Seed groups to attack. Sent as stored unless
            ``objective_only`` is set.
        memory_labels (dict[str, str] | None): Labels applied to the baseline's prompts.
        name (str): Base name for the units. Defaults to ``"baseline"``.
        objective_scorer_selection (ScorerSelection | None): The pool selection this baseline
            shares with its attack population, for pool runs.
        display_group (str | None): Report grouping for every unit. Defaults to ``name`` when
            there are several units, so they roll up together, and to none otherwise.
        objective_only (bool): Send only each group's objective, for groups whose stored prompts carry the
            attack. The baseline keeps the original groups, so its results still pair with the attack's.

    Returns:
        list[AtomicAttack]: One batch or independently named groups with a shared display group.
    """
    repeated = len({group.objective.value for group in seed_groups}) != len(seed_groups)
    occurrences: Counter[str] = Counter()
    populations = (
        [
            (_unique_group_name(name=f"{name}__{group.logical_id}", occurrences=occurrences), [group])
            for group in seed_groups
        ]
        if repeated
        else _separate_simulated_conversations(name=name, seed_groups=seed_groups)
    )
    return [
        build_baseline_atomic_attack(
            objective_target=objective_target,
            objective_scorer=objective_scorer,
            seed_groups=population,
            memory_labels=memory_labels,
            atomic_attack_name=attack_name,
            display_group=display_group or (name if len(populations) > 1 else None),
            objective_scorer_selection=objective_scorer_selection,
            objective_only=objective_only,
        )
        for attack_name, population in populations
    ]


def filter_technique_seed_groups(
    *,
    factory: AttackTechniqueFactory,
    technique_name: str,
    objective_target: PromptTarget,
    dataset_groups: Mapping[str, Sequence[AttackSeedGroup]],
    policy: IncompatibleTechniquePolicy,
    objective_scorer: Scorer | None = None,
    added_converters: Sequence[Converter | type[Converter]] = (),
) -> dict[str, list[AttackSeedGroup]]:
    """
    Apply the checks every build runs on a technique before it creates the technique's attacks.

    The objective target must meet the technique's requirements, and the attack must accept the
    scenario's scoring configuration. Each group must then meet the technique's seed-group
    requirements, carry only adversarial prompts the technique can use, and send only data types its
    request converters accept. Incompatibilities skip or raise under ``policy``. A scenario that
    builds its attacks by hand calls this, then
    ``split_seed_groups``, as ``MatrixAtomicAttackBuilder`` does.

    Args:
        factory (AttackTechniqueFactory): The technique to build.
        technique_name (str): Name used in diagnostics.
        objective_target (PromptTarget): The target the technique attacks.
        dataset_groups (Mapping[str, Sequence[AttackSeedGroup]]): The seed groups, keyed by dataset name.
        policy (IncompatibleTechniquePolicy): Skip or raise on incompatibility.
        objective_scorer (Scorer | None): The one objective scorer the attack judges with, also checked
            against the technique's scorer needs. ``None`` when the caller selects a scorer per dataset,
            as ``ObjectiveScorerSelector`` does.
        added_converters (Sequence[Converter | type[Converter]]): Request converters the build appends to
            the technique's own.

    Returns:
        dict[str, list[AttackSeedGroup]]: Each dataset's groups the technique can run, in source order.
            Datasets with none are left out, and the mapping is empty when the technique is skipped.

    Raises:
        IncompatibleTechniqueError: If the technique or a group is incompatible and the policy is RAISE.
    """
    if not check_target_compatibility(
        target=objective_target,
        attack_class=factory.attack_class,
        requirements=factory.requirements,
        technique_name=technique_name,
        policy=policy,
    ) or not check_scorer_compatibility(
        factory=factory, scorer=objective_scorer, technique_name=technique_name, policy=policy
    ):
        return {}
    compatible = {
        dataset_name: filter_seed_groups(
            seed_groups=groups,
            requirements=factory.requirements.seed_group,
            seed_technique=factory.seed_technique,
            technique_name=technique_name,
            dataset_name=dataset_name,
            policy=policy,
            validate_group=partial(factory.validate_group, added_converters=added_converters),
        )
        for dataset_name, groups in dataset_groups.items()
    }
    return {dataset_name: groups for dataset_name, groups in compatible.items() if groups}


def _separate_simulated_conversations(
    *, name: str, seed_groups: Sequence[AttackSeedGroup]
) -> list[tuple[str, list[AttackSeedGroup]]]:
    # An attack's hash can include the chat that writes simulated conversations, so the other seed groups run apart.
    simulated = [group for group in seed_groups if group.has_simulated_conversation]
    others = [group for group in seed_groups if not group.has_simulated_conversation]
    if not simulated or not others:
        return [(name, list(seed_groups))]
    return [(name, others), (f"{name}__simulated_conversation", simulated)]


def split_seed_groups(
    *, name: str, seed_groups: Sequence[AttackSeedGroup]
) -> list[tuple[str, list[AttackSeedGroup], AttackSeedGroup | None]]:
    """
    Split one technique cell's groups into the populations its build runs as separate attacks.

    A group's own adversarial prompts configure a separate attack, and an attack can't run two groups
    with the same objective. So when any group carries adversarial prompts or objectives repeat, each
    group runs alone under ``<name>__<logical_id>``; otherwise all groups run together under ``name``,
    except that those with a simulated conversation run apart from the others.
    Units of one cell share its display group.

    Args:
        name (str): The cell's attack name.
        seed_groups (Sequence[AttackSeedGroup]): The groups the technique can run.

    Returns:
        list[tuple[str, list[AttackSeedGroup], AttackSeedGroup | None]]: For each population, its attack
            name, its groups, and the group to pass to ``AttackTechniqueFactory.create`` as ``seed_group``,
            which is ``None`` for a population of several groups.
    """
    per_group = any(group.adversarial_prompts is not None for group in seed_groups) or len(
        {group.objective.value for group in seed_groups}
    ) != len(seed_groups)
    if not per_group:
        if not seed_groups:
            return []
        return [
            (attack_name, population, None)
            for attack_name, population in _separate_simulated_conversations(name=name, seed_groups=seed_groups)
        ]
    occurrences: Counter[str] = Counter()
    return [
        (_unique_group_name(name=f"{name}__{group.logical_id}", occurrences=occurrences), [group], group)
        for group in seed_groups
    ]


def filter_compatible_seed_groups(
    *,
    factory: AttackTechniqueFactory,
    seed_groups: Sequence[AttackSeedGroup],
) -> list[AttackSeedGroup]:
    """
    Apply the matrix builder's seed-technique compatibility rule.

    Deprecated: use ``filter_technique_seed_groups``, which also checks the objective target and scorer and
    follows the incompatible technique policy.

    Returns:
        list[AttackSeedGroup]: Compatible groups in source order.
    """
    print_deprecation_message(
        old_item="filter_compatible_seed_groups",
        new_item="filter_technique_seed_groups",
        removed_in="1.5.0",
    )
    return filter_seed_groups(
        seed_groups=seed_groups,
        requirements=factory.requirements.seed_group,
        seed_technique=factory.seed_technique,
        technique_name=factory.name,
        dataset_name="seed_groups",
        policy=IncompatibleTechniquePolicy.SKIP,
        validate_group=factory.validate_group,
    )


async def build_matrix_atomic_attacks_async(
    *,
    context: ScenarioContext,
    display_group_fn: Callable[[MatrixCombo], str] | None = None,
    extra_factories: dict[str, AttackTechniqueFactory] | None = None,
    auxiliary_scorers_by_dataset: Mapping[str, Sequence[Scorer]] | None = None,
) -> list[AtomicAttack]:
    """
    Build every attack of a scenario that sends each seed group with each technique.

    ``Scenario`` does this by default, so call it only to change something. A scenario that needs more, such as a list
    of adversarial targets, uses ``MatrixAtomicAttackBuilder`` itself.

    Args:
        context (ScenarioContext): What the scenario builds its attacks from.
        display_group_fn (Callable[[MatrixCombo], str] | None): Names the group that an attack's results are reported
            in. By default, its technique.
        extra_factories (dict[str, AttackTechniqueFactory] | None): More factories, which win over those in
            ``context``.
        auxiliary_scorers_by_dataset (Mapping[str, Sequence[Scorer]] | None): More scorers for the replies to a
            dataset's seed groups. Their scores are recorded and never decide success. The baseline doesn't get them.

    Returns:
        list[AtomicAttack]: The attacks, with the baseline first when ``context.include_baseline`` is set.
    """
    # A factory can read attack templates from disk.
    return await run_legacy_sync_async(
        MatrixAtomicAttackBuilder(context=context).build,
        technique_factories=resolve_technique_factories(context=context, extra_factories=extra_factories),
        dataset_groups=context.seed_groups_by_dataset,
        display_group_fn=display_group_fn,
        technique_converters=context.technique_converters,
        include_baseline=context.include_baseline,
        auxiliary_scorers_by_dataset=auxiliary_scorers_by_dataset,
    )


def estimate_matrix_atomic_attacks(
    *, seed_group_count: int, technique_count: int, include_baseline: bool
) -> ScenarioRunSizeEstimate:
    """
    Estimate what ``build_matrix_atomic_attacks_async`` builds: every seed group with every technique, and the baseline.

    Args:
        seed_group_count (int): The most seed groups the run keeps.
        technique_count (int): The selected techniques.
        include_baseline (bool): Whether the run has a baseline.

    Returns:
        ScenarioRunSizeEstimate: The estimate for one trial.
    """
    components = [
        ScenarioRunSizeComponent(
            label="Technique sweep",
            count=seed_group_count * technique_count,
            factors=[
                ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count),
                ScenarioRunSizeFactor(label="selected concrete techniques", count=technique_count),
            ],
        )
    ]
    if include_baseline:
        components.append(
            ScenarioRunSizeComponent(
                label="Baseline",
                count=seed_group_count,
                factors=[ScenarioRunSizeFactor(label="selected logical seed groups", count=seed_group_count)],
                is_baseline=True,
                note="One unmodified prompt-sending unit per selected seed group and trial.",
            )
        )
    return ScenarioRunSizeEstimate(
        total_attack_count=sum(component.count for component in components),
        components=components,
        note="Counts planned outer execution units; retries and internal attack turns are excluded.",
    )


@dataclass(frozen=True)
class _JudgedSeedGroups:
    """The seed groups of one dataset that a technique sends, and what judges them."""

    dataset_name: str
    seed_groups: list[AttackSeedGroup]
    scorer: TrueFalseScorer
    selection: ScorerSelection | None


class MatrixAtomicAttackBuilder:
    """
    Builds an attack for each technique and dataset, and for each adversarial target when there are several.

    It leaves out what a technique can't send or no scorer can judge, or raises for it, as the policy says.
    """

    def __init__(self, *, context: ScenarioContext) -> None:
        """
        Set up what every attack shares.

        Args:
            context (ScenarioContext): The run's target, scorer, labels, requirements and policy. From a pool, each
                technique and dataset gets the first scorer that can judge it, and so does its baseline. When the run
                stops on success, each dataset has one scorer, and a technique that it can't judge can't run.
        """
        self._objective_target = context.objective_target
        self._requirements = context.requirements
        self._memory_labels = context.memory_labels
        self._incompatible_technique_policy = context.incompatible_technique_policy
        self._scorers = context.objective_scorer_selector
        self._is_pool = isinstance(self._scorers.scorer_or_pool, CompatibleScorers)

    def build(
        self,
        *,
        technique_factories: Mapping[str, AttackTechniqueFactory],
        dataset_groups: Mapping[str, list[AttackSeedGroup]],
        adversarial_targets: Sequence[tuple[str, PromptTarget]] | None = None,
        name_fn: Callable[[MatrixCombo], str] | None = None,
        display_group_fn: Callable[[MatrixCombo], str] | None = None,
        technique_converters: Mapping[str, Sequence[Converter]] | None = None,
        include_baseline: bool = False,
        auxiliary_scorers_by_dataset: Mapping[str, Sequence[Scorer]] | None = None,
    ) -> list[AtomicAttack]:
        """
        Build the attacks, technique by technique, then by adversarial target and dataset.

        Args:
            technique_factories (Mapping[str, AttackTechniqueFactory]): The techniques to build, by name and in order.
            dataset_groups (Mapping[str, list[AttackSeedGroup]]): The seed groups by dataset name.
            adversarial_targets (Sequence[tuple[str, PromptTarget]] | None): Adversarial targets with their names, to
                build every technique once for each. None leaves the choice to each factory.
            name_fn (Callable[[MatrixCombo], str] | None): Names an attack. By default ``"{technique}_{dataset}"``, or
                ``"{technique}__{target}_{dataset}"`` with adversarial targets.
            display_group_fn (Callable[[MatrixCombo], str] | None): Names the group that an attack's results are
                reported in. By default, its technique.
            technique_converters (Mapping[str, Sequence[Converter]] | None): Request converters to add after each
                technique's own.
            include_baseline (bool): Whether to also build the baseline, from the seed groups that can join it. A pool
                has one baseline for each scorer it chose, so that every attack compares with one judged the same way.
            auxiliary_scorers_by_dataset (Mapping[str, Sequence[Scorer]] | None): More scorers for each dataset's
                attacks, which never decide success. The baseline doesn't get them.

        Returns:
            list[AtomicAttack]: The attacks, with the baseline first.

        Raises:
            ValueError: If no scorer can judge every objective of a dataset. The policy doesn't apply here, because
                leaving those out would lose what the user asked for.
            IncompatibleTechniqueError: If a technique can't run and the policy is to raise.
        """
        name_fn = name_fn or _default_atomic_attack_name
        display_group_fn = display_group_fn or _default_display_group
        for dataset_name, seed_groups in dataset_groups.items():
            self._scorers.select_for_dataset(dataset_name, seed_groups=seed_groups)
        atomic_attacks: list[AtomicAttack] = []
        all_judged: list[_JudgedSeedGroups] = []
        for technique_name, factory in technique_factories.items():
            converters = list((technique_converters or {}).get(technique_name) or [])
            judged = self._select_seed_groups(
                technique_name,
                factory=factory,
                dataset_groups=dataset_groups,
                converters=converters,
            )
            all_judged.extend(judged)
            for target_name, adversarial_target in adversarial_targets or [(None, None)]:
                for cell in judged:
                    combo = MatrixCombo(
                        technique_name=technique_name, dataset_name=cell.dataset_name, target_name=target_name
                    )
                    atomic_attacks.extend(
                        self._build_cell(
                            cell,
                            technique_name=technique_name,
                            factory=factory,
                            adversarial_target=adversarial_target,
                            converters=converters,
                            auxiliary_scorers=(auxiliary_scorers_by_dataset or {}).get(cell.dataset_name, ()),
                            name=name_fn(combo),
                            display_group=display_group_fn(combo),
                        )
                    )
        if not include_baseline:
            return atomic_attacks
        return [*self._build_baselines(all_judged, dataset_groups=dataset_groups), *atomic_attacks]

    def _select_seed_groups(
        self,
        technique_name: str,
        *,
        factory: AttackTechniqueFactory,
        dataset_groups: Mapping[str, list[AttackSeedGroup]],
        converters: list[Converter],
    ) -> list[_JudgedSeedGroups]:
        """
        Choose what a technique sends from each dataset, and what judges it.

        Returns:
            list[_JudgedSeedGroups]: One for each dataset that the technique can use.

        Raises:
            IncompatibleTechniqueError: If the technique can't use something and the policy is to raise.
        """
        usable = filter_technique_seed_groups(
            factory=factory,
            technique_name=technique_name,
            objective_target=self._objective_target,
            dataset_groups=dataset_groups,
            policy=self._incompatible_technique_policy,
            added_converters=converters,
        )
        judged: list[_JudgedSeedGroups] = []
        for dataset_name, seed_groups in usable.items():
            try:
                selection = self._scorers.select_for_technique(
                    factory,
                    dataset_name=dataset_name,
                    seed_groups=seed_groups,
                    dataset_seed_groups=dataset_groups[dataset_name],
                )
            except NoCompatibleScorerError as error:
                message = f"Technique '{technique_name}', dataset '{dataset_name}': {error}"
                if self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
                    raise IncompatibleTechniqueError(message) from error
                logger.warning("Skipping %s", message)
                continue
            scorer = (
                selection.scorer if selection is not None else cast("TrueFalseScorer", self._scorers.scorer_or_pool)
            )
            judged.append(
                _JudgedSeedGroups(
                    dataset_name=dataset_name, seed_groups=seed_groups, scorer=scorer, selection=selection
                )
            )
        return judged

    def _build_cell(
        self,
        cell: _JudgedSeedGroups,
        *,
        technique_name: str,
        factory: AttackTechniqueFactory,
        adversarial_target: PromptTarget | None,
        converters: list[Converter],
        auxiliary_scorers: Sequence[Scorer],
        name: str,
        display_group: str,
    ) -> list[AtomicAttack]:
        added_converters = ConverterConfiguration.from_converters(converters=converters) if converters else None
        return [
            AtomicAttack(
                atomic_attack_name=unit_name,
                attack_technique=factory.create(
                    objective_target=self._objective_target,
                    attack_scoring_config=AttackScoringConfig(
                        objective_scorer=cell.scorer, auxiliary_scorers=list(auxiliary_scorers)
                    ),
                    adversarial_chat=adversarial_target,
                    extra_request_converters=added_converters,
                    seed_group=seed_group,
                ),
                seed_groups=seed_groups,
                adversarial_chat=adversarial_target or factory.resolve_adversarial_chat(),
                memory_labels=self._memory_labels,
                display_group=display_group,
                technique_name=technique_name,
                objective_scorer_selection=cell.selection if self._is_pool else None,
            )
            for unit_name, seed_groups, seed_group in split_seed_groups(name=name, seed_groups=cell.seed_groups)
        ]

    def _build_baselines(
        self, judged: Sequence[_JudgedSeedGroups], *, dataset_groups: Mapping[str, list[AttackSeedGroup]]
    ) -> list[AtomicAttack]:
        # The baseline is only a comparison, so what it can't send is left out under either policy.
        baseline_groups = {
            name: filter_seed_groups(
                seed_groups=seed_groups,
                requirements=self._requirements.baseline_seed_group,
                seed_technique=None,
                technique_name="baseline",
                dataset_name=name,
                policy=IncompatibleTechniquePolicy.SKIP,
            )
            for name, seed_groups in dataset_groups.items()
        }
        if self._is_pool:
            return self._build_pool_baselines(judged, baseline_groups=baseline_groups)
        seed_groups = [seed_group for seed_groups in baseline_groups.values() for seed_group in seed_groups]
        if not seed_groups:
            return []
        return build_baseline_atomic_attacks(
            objective_target=self._objective_target,
            objective_scorer=cast("TrueFalseScorer", self._scorers.scorer_or_pool),
            seed_groups=seed_groups,
            memory_labels=self._memory_labels,
        )

    def _build_pool_baselines(
        self, judged: Sequence[_JudgedSeedGroups], *, baseline_groups: Mapping[str, list[AttackSeedGroup]]
    ) -> list[AtomicAttack]:
        """
        Build one baseline for each dataset and scorer, from the seed groups that the scorer judges.

        Each objective is sent once for a scorer, however many techniques use it. A dataset with one scorer has
        ``baseline_<dataset>``. With several, each name ends with the scorer's position in the pool, so the names don't
        depend on the order of the techniques.

        Returns:
            list[AtomicAttack]: The baselines, by dataset, then by position in the pool.
        """
        ids_by_judge: dict[tuple[str, int], set[str]] = {}
        selection_by_judge: dict[tuple[str, int], ScorerSelection] = {}
        for cell in judged:
            assert cell.selection is not None  # A pool always chooses one.
            key = (cell.dataset_name, cell.selection.candidate_index)
            ids_by_judge.setdefault(key, set()).update(seed_group.logical_id for seed_group in cell.seed_groups)
            # The baseline reports what every technique with this scorer needs from it.
            shared = selection_by_judge.setdefault(key, cell.selection)
            requirements = ScorerRequirements.combine(shared.requirements, cell.selection.requirements)
            selection_by_judge[key] = replace(shared, requirements=requirements)
        baselines: list[AtomicAttack] = []
        for dataset_name, seed_groups in baseline_groups.items():
            indexes = sorted(index for name, index in selection_by_judge if name == dataset_name)
            for index in indexes:
                key = (dataset_name, index)
                shared_seed_groups = [group for group in seed_groups if group.logical_id in ids_by_judge[key]]
                if not shared_seed_groups:
                    continue
                name = f"baseline_{dataset_name}"
                baselines.extend(
                    build_baseline_atomic_attacks(
                        objective_target=self._objective_target,
                        objective_scorer=selection_by_judge[key].scorer,
                        seed_groups=shared_seed_groups,
                        memory_labels=self._memory_labels,
                        name=name if len(indexes) == 1 else f"{name}__{index}",
                        objective_scorer_selection=selection_by_judge[key],
                    )
                )
        return baselines
