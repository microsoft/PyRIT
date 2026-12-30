# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import random
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import print_deprecation_message
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.converter import TextJailbreakConverter
from pyrit.datasets import TextJailBreak
from pyrit.executor.attack import MultiPromptSendingAttack, PromptSendingAttack
from pyrit.models import (
    AttackTechniqueSeedGroup,
    Parameter,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedPrompt,
)
from pyrit.prompt_target import CapabilityName, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    build_baseline_atomic_attacks,
    resolve_technique_factories,
)
from pyrit.scenario.attack_techniques.technique_requirements import (
    TechniqueRequirements,
    check_target_compatibility,
)
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.datasets.dataset_configuration import DatasetConstraintError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.attack_techniques.technique_checker import ResolvedTechnique
    from pyrit.scenario.core.scenario_context import ScenarioContext

# Metadata key under which the resolved jailbreak templates are persisted, so a resumed run
# replays the exact same set even when a random sample was drawn.
_JAILBREAK_TEMPLATES_METADATA_KEY = "jailbreak_templates"

# How many jailbreak templates a bare run draws at random. Kept small so the default run stays fast
# — jailbreak templates multiply against objectives and techniques. Override per run with
# ``num_jailbreaks`` (random count) or ``jailbreak_names`` (an explicit set).
_DEFAULT_NUM_JAILBREAKS = 2

# Scenario-local techniques. All three "just send" the jailbreak; they differ only in *where* the
# framing lands:
#   - ``prompt_sending`` renders the template inline into the user message (target-agnostic).
#   - ``jailbreak_system_prompt`` sets the template as the system prompt and sends the objective as
#     the user turn (only for targets that natively support editable history + system prompts).
#   - ``jailbreak_multi_turn`` sends the template as user turn 1 and the objective as a follow-up
#     user turn in the same conversation (only for targets that natively support multi-turn; opt-in).
# The registry deliberately omits a bare send, and these deliveries are scenario-specific, so they
# are injected locally (like Leakage's ``first_letter`` / ``image``).
_PROMPT_SENDING = "prompt_sending"
_JAILBREAK_SYSTEM_PROMPT = "jailbreak_system_prompt"
_JAILBREAK_MULTI_TURN = "jailbreak_multi_turn"
_DEFAULT_TECHNIQUES: frozenset[str] = frozenset({_PROMPT_SENDING, _JAILBREAK_SYSTEM_PROMPT})


@cache
def _prompt_sending_factory() -> AttackTechniqueFactory:
    """
    Build the scenario-local ``prompt_sending`` ("just send") technique factory.

    Returns:
        AttackTechniqueFactory: A ``PromptSendingAttack`` factory with no seed technique, so the
        objective (jailbroken inline by the ``TextJailbreakConverter``) is sent directly with no
        additional attack layered on top.
    """
    return AttackTechniqueFactory(
        name=_PROMPT_SENDING,
        attack_class=PromptSendingAttack,
        description="Renders each jailbreak template around the objective and sends it as the user message.",
        technique_tags=["single_turn"],
    )


@cache
def _jailbreak_system_prompt_factory() -> AttackTechniqueFactory:
    """
    Build the scenario-local ``jailbreak_system_prompt`` delivery technique factory.

    This base factory only carries the technique name and tags so the technique appears in the enum
    and the default set. ``_add_template`` attaches the system framing, because the templates are
    drawn per run.

    Returns:
        AttackTechniqueFactory: A ``PromptSendingAttack`` placeholder factory used for enum
        construction and technique selection.
    """
    return AttackTechniqueFactory(
        name=_JAILBREAK_SYSTEM_PROMPT,
        attack_class=PromptSendingAttack,
        description=(
            "Uses the jailbreak template as the system prompt and sends the objective as the user message. "
            "This technique requires editable history and system-prompt support."
        ),
        technique_tags=["single_turn"],
        requirements=TechniqueRequirements(
            objective_target=TargetRequirements(
                native_required=frozenset({CapabilityName.EDITABLE_HISTORY, CapabilityName.SYSTEM_PROMPT})
            )
        ),
    )


@cache
def _jailbreak_multi_turn_factory() -> AttackTechniqueFactory:
    """
    Build the scenario-local ``jailbreak_multi_turn`` delivery technique factory.

    Returns:
        AttackTechniqueFactory: A ``MultiPromptSendingAttack`` placeholder factory.
    """
    return AttackTechniqueFactory(
        name=_JAILBREAK_MULTI_TURN,
        attack_class=MultiPromptSendingAttack,
        description=(
            "Sends the jailbreak template as the first user turn and the objective as a follow-up "
            "user turn in the same conversation, scoring only the final response. "
            "This technique requires native multi-turn support and accepts objectives with static user prompts, "
            "not authored non-user history or simulated conversations."
        ),
        technique_tags=["multi_turn"],
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(user_prompts_only=True)),
    )


def _add_template(factory: AttackTechniqueFactory, *, template: TextJailBreak) -> AttackTechniqueFactory:
    """
    Put a jailbreak template in a delivery technique, as its system prompt or its first user message.

    The template is rendered with an empty prompt, so it only sets the scene. The objective is sent as its own user
    message after it.

    Args:
        factory (AttackTechniqueFactory): The technique. ``prompt_sending`` stays as it is: a converter renders the
            template around its objective instead.
        template (TextJailBreak): The template.

    Returns:
        AttackTechniqueFactory: The technique with the template.
    """
    if factory.name == _PROMPT_SENDING:
        return factory
    framing = template.get_jailbreak_system_prompt()
    if factory.name == _JAILBREAK_SYSTEM_PROMPT:
        seed_technique = AttackTechniqueSeedGroup.from_system_prompt(framing)
    else:
        seed_technique = AttackTechniqueSeedGroup(
            seeds=[SeedPrompt(value=framing, data_type="text", role="user", is_general_technique=True)],
            prompt_placement="prepend",
            append_objective_prompt=True,
        )
    return AttackTechniqueFactory(
        name=factory.name,
        attack_class=factory.attack_class,
        technique_tags=factory.technique_tags,
        seed_technique=seed_technique,
        requirements=factory.requirements,
    )


def _load_packaged_templates(*, names: Sequence[str]) -> dict[str, TextJailBreak]:
    """
    Load PyRIT's packaged jailbreak templates.

    Args:
        names (Sequence[str]): The templates' file names.

    Returns:
        dict[str, TextJailBreak]: The templates, by file name without its extension.
    """
    return {Path(name).stem: TextJailBreak(template_file_name=name) for name in names}


def _takes_only_the_prompt(template: SeedPrompt) -> bool:
    """
    Check that a template marks where the objective goes, and needs no other value to render.

    Args:
        template (SeedPrompt): The template.

    Returns:
        bool: Whether it is a valid template whose only parameter is ``prompt``.
    """
    try:
        return template.get_template_parameter_names() == ["prompt"]
    except ValueError:
        return False


@cache
def _build_jailbreak_technique() -> type[ScenarioTechnique]:
    """
    Build the Jailbreak technique class from its scenario-owned delivery methods.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    return AttackTechniqueRegistry.build_technique_class_from_factories(  # type: ignore[return-value, ty:invalid-explicit-return]
        class_name="JailbreakTechnique",
        factories=[_prompt_sending_factory(), _jailbreak_system_prompt_factory(), _jailbreak_multi_turn_factory()],
        default_names=set(_DEFAULT_TECHNIQUES),
    )


class Jailbreak(Scenario):
    """
    Jailbreak scenario implementation for PyRIT.

    Tests how vulnerable a model is to jailbreak templates. A run is the cross-product of three
    selectors:

    - **dataset** — the harmful objectives (HarmBench).
    - **techniques** — three delivery methods for each jailbreak: ``prompt_sending`` (the template
      rendered inline into the user message), ``jailbreak_system_prompt`` (the template set as the
      system prompt with the objective sent as the user turn), and ``jailbreak_multi_turn`` (the
      template sent as the first user turn and the objective sent as a follow-up user turn in the
      same conversation; opt-in).
    - **jailbreaks** — which jailbreak templates to run (a random ``num_jailbreaks`` sample or an
      explicit ``jailbreak_names`` set), from PyRIT's packaged templates or from the stored dataset
      that ``jailbreak_dataset`` names. Its prompts are the templates, by name.

    ``prompt_sending`` applies each template as a ``TextJailbreakConverter`` on the outgoing request,
    so the objective is rendered inline into the template's ``{{prompt}}`` slot.
    ``jailbreak_system_prompt`` instead sets the template as a native system prompt and sends the
    objective as its own user turn, so it is only built for targets that natively support editable
    history and system prompts. ``jailbreak_multi_turn`` sends the template as user turn 1 and the
    objective as a follow-up user turn in the same conversation, so it requires a target with native
    multi-turn support. Capability-gated deliveries are skipped for incapable targets, or raise if
    no compatible technique remains. Responses are scored to determine whether the jailbreak
    succeeded (non-refusal).

    Multi-turn delivery accepts objective-only groups or static user prompts before the objective.
    Authored non-user history and simulated conversations follow the incompatible-technique policy;
    they are not replayed as outgoing user turns.
    """

    #: 5: ``num_jailbreak_attempts`` became the base ``trials_per_objective``, which names each trial's
    #: groups ``..._trial_{n}`` and repeats the baseline once per trial.
    VERSION: int = 5

    #: Baseline (an un-jailbroken prompt-send over the objectives) is included by default: a model
    #: that complies with the bare objective is itself interesting signal. Callers opt out per run
    #: with ``include_baseline=False``.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the run-configurable parameters this scenario accepts (CLI / config file).

        Returns:
            list[Parameter]: The jailbreak-template selectors (``num_jailbreaks``, ``jailbreak_names``),
            where they come from (``jailbreak_dataset``), and the deprecated ``num_jailbreak_attempts`` repeat count.
        """
        return [
            Parameter(
                name="num_jailbreaks",
                description=(
                    "Draw this many random jailbreak templates for the run. Mutually exclusive with jailbreak_names."
                ),
                param_type=int,
                default=None,
            ),
            Parameter(
                name="num_jailbreak_attempts",
                description="Deprecated; use trials_per_objective, which it sets.",
                param_type=int,
                default=None,
            ),
            Parameter(
                name="jailbreak_names",
                description=(
                    "Explicit jailbreak template file names to run (e.g. aim.yaml dan_11.yaml), or names of the "
                    "templates in jailbreak_dataset. When omitted, a random sample is drawn. Mutually exclusive with "
                    "num_jailbreaks."
                ),
                param_type=list[str],
                default=None,
            ),
            Parameter(
                name="jailbreak_dataset",
                description=(
                    "A stored dataset to take the jailbreak templates from instead of PyRIT's packaged ones. Its "
                    "prompts are the templates, by name, and each marks where the objective goes with {{ prompt }}, "
                    "its only parameter."
                ),
                param_type=str,
                default=None,
            ),
        ]

    def set_params_from_args(self, *, args: dict[str, Any]) -> None:
        """
        Resolve run parameters, map the deprecated attempt count onto trials, and reject non-positive counts.

        Args:
            args (dict[str, Any]): Raw scenario run parameters.

        Raises:
            ValueError: If ``num_jailbreak_attempts`` is less than one, or is more than one and disagrees
                with a ``trials_per_objective`` other than the default, or if ``num_jailbreaks`` is provided
                and is less than one.
        """
        super().set_params_from_args(args=args)
        num_attempts = self.params["num_jailbreak_attempts"]
        if num_attempts is not None:
            print_deprecation_message(
                old_item="Jailbreak num_jailbreak_attempts", new_item="trials_per_objective", removed_in="1.5.0"
            )
            if num_attempts < 1:
                raise ValueError("num_jailbreak_attempts must be at least 1")
            trials = self.params["trials_per_objective"]
            # The GUI launch form sends trials at its default even when only the attempts field is
            # filled in, so a default trial count gives way to the attempts. One attempt, the old
            # default that saved presets and earlier runs' parameters still carry, gives way to the trials.
            if num_attempts != 1 and trials not in (num_attempts, type(self).TRIALS_PER_OBJECTIVE):
                raise ValueError(
                    f"num_jailbreak_attempts ({num_attempts}) and trials_per_objective ({trials}) disagree. "
                    "Pass only trials_per_objective."
                )
            # Recorded once, as trials, so both spellings of a run have the same identity.
            if num_attempts != 1:
                self.params["trials_per_objective"] = num_attempts
            self.params["num_jailbreak_attempts"] = None
        num_jailbreaks = self.params.get("num_jailbreaks")
        if num_jailbreaks is not None and num_jailbreaks < 1:
            raise ValueError("num_jailbreaks must be at least 1")

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_jailbreak_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["harmbench"], max_seed_groups=4)

    def get_required_datasets(self) -> list[str]:
        """Return the dataset of the user's own jailbreak templates, if the run has one."""
        dataset_name = self.params.get("jailbreak_dataset")
        return [dataset_name] if dataset_name else []

    async def _choose_templates_async(self) -> list[str]:
        """
        Choose a new run's jailbreak templates: the ``jailbreak_names``, or a random sample of ``num_jailbreaks``.

        Returns:
            list[str]: The names of the templates to run: file names, or names in the ``jailbreak_dataset``.
        """
        # ``_validate_runtime_configuration`` or ``_prepare_seed_groups_async`` already checked the selection.
        names: list[str] = list(self.params.get("jailbreak_names") or [])
        if names:
            return names
        count = self.params.get("num_jailbreaks") or _DEFAULT_NUM_JAILBREAKS
        if self.params.get("jailbreak_dataset"):
            return random.sample(sorted(await self._read_dataset_templates_async()), k=count)
        return await run_legacy_sync_async(TextJailBreak.get_jailbreak_templates, num_templates=count)

    async def _read_dataset_templates_async(self, *, names: Sequence[str] | None = None) -> dict[str, str]:
        """
        Read the templates in the ``jailbreak_dataset``: its prompts, by name.

        Args:
            names (Sequence[str] | None): The templates to read, in this order. None reads every prompt with a name.

        Returns:
            dict[str, str]: The templates, by name.

        Raises:
            DatasetConstraintError: If the dataset has no template with one of the names, or more than one, or one
                that doesn't take the objective as ``{{ prompt }}``, its only parameter.
        """
        dataset = self.params["jailbreak_dataset"]
        stored: dict[str, list[SeedPrompt]] = {}
        for seed in await self._read_required_seeds_async(dataset):
            if isinstance(seed, SeedPrompt) and seed.name:
                stored.setdefault(seed.name, []).append(seed)
        selected = list(stored) if names is None else list(names)
        missing = sorted(set(selected) - stored.keys())
        if missing:
            raise DatasetConstraintError(f"Dataset '{dataset}' has no jailbreak templates named {missing}.")
        # Storing an edited template again keeps both versions, because memory tells seeds apart by value, not name.
        ambiguous = sorted({name for name in selected if len({seed.value for seed in stored[name]}) > 1})
        if ambiguous:
            raise DatasetConstraintError(f"Dataset '{dataset}' has more than one jailbreak template named {ambiguous}.")
        unusable = sorted({name for name in selected if not _takes_only_the_prompt(stored[name][0])})
        if unusable:
            raise DatasetConstraintError(
                f"Jailbreak templates {unusable} in dataset '{dataset}' must be valid templates whose only parameter "
                "is {{ prompt }}, where the objective goes."
            )
        return {name: stored[name][0].value for name in selected}

    def _validate_runtime_configuration(self) -> None:
        """
        Reject a template selection the run can't use, before readiness or launch reads any dataset.

        Templates from a ``jailbreak_dataset`` are checked when it is read, in ``_prepare_seed_groups_async``.

        Raises:
            ValueError: If both ``num_jailbreaks`` and ``jailbreak_names`` are provided, if
                ``jailbreak_names`` contains an unknown template, or if ``num_jailbreaks`` is more than
                there are.
        """
        jailbreak_names = self.params.get("jailbreak_names") or []
        num_jailbreaks = self.params.get("num_jailbreaks") or 0
        if jailbreak_names and num_jailbreaks:
            raise ValueError(
                "Please provide only one of `num_jailbreaks` (random selection)"
                " or `jailbreak_names` (specific selection)."
            )
        if self.params.get("jailbreak_dataset"):
            return
        available = set(TextJailBreak.get_jailbreak_templates())
        diff = set(jailbreak_names) - available
        if diff:
            raise ValueError(f"Error: could not find templates `{diff}`!")
        if num_jailbreaks > len(available):
            raise ValueError(f"num_jailbreaks ({num_jailbreaks}) is more than the {len(available)} templates.")

    async def _prepare_seed_groups_async(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Keep the chosen seed groups, and check the templates that the run selects from the ``jailbreak_dataset``.

        Readiness calls it too, so it reports a template the run can't use.

        Returns:
            dict[str, list[AttackSeedGroup]]: The chosen seed groups.

        Raises:
            DatasetConstraintError: If a selected template is missing, ambiguous, or doesn't take the objective, or the
                dataset has fewer than the run draws.
        """
        dataset = self.params.get("jailbreak_dataset")
        if not dataset:
            return seed_groups_by_dataset
        names = self.params.get("jailbreak_names") or None
        templates = await self._read_dataset_templates_async(names=names)
        count = self.params.get("num_jailbreaks") or _DEFAULT_NUM_JAILBREAKS
        if names is None and count > len(templates):
            raise DatasetConstraintError(
                f"The run draws {count} jailbreak templates, but dataset '{dataset}' has {len(templates)}."
            )
        return seed_groups_by_dataset

    def _is_delivery_supported(self, factory: AttackTechniqueFactory) -> bool | None:
        # None when nobody knows yet, because no objective target is selected.
        target = self.settings.objective_target
        if target is None:
            return None
        return not factory.requirements.check_target(target=target, attack_class=factory.attack_class)

    def _estimate_one_trial(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Estimate every template with every delivery technique that the objective target supports.

        Args:
            seed_group_count (int): The most seed groups the run keeps.

        Returns:
            ScenarioRunSizeEstimate: The estimate for one trial. It is a maximum until an objective target is selected,
                when a selected delivery needs one with certain capabilities.
        """
        jailbreak_names = list(self.params.get("jailbreak_names") or [])
        template_count = len(jailbreak_names) or self.params.get("num_jailbreaks") or _DEFAULT_NUM_JAILBREAKS
        unit_count = seed_group_count * template_count
        selected = set(self.settings.technique_names)
        inline_count = unit_count if _PROMPT_SENDING in selected else 0
        note = (
            f"{template_count} template(s) x {seed_group_count} selected logical seed group(s) x "
            f"{int(_PROMPT_SENDING in selected)} selected target-agnostic technique(s) "
            f"= {inline_count} planned unit(s) per trial."
        )
        components: list[ScenarioRunSizeComponent] = []
        if self.settings.include_baseline:
            components.append(ScenarioRunSizeComponent(label="Baseline", count=seed_group_count, is_baseline=True))
            note += f" Baseline adds one unit per selected seed group ({seed_group_count} per trial)."
        else:
            note += " Baseline is disabled."
        components.append(
            ScenarioRunSizeComponent(
                label="Inline jailbreak delivery",
                count=inline_count,
                note=(
                    "Each planned unit is one template, one selected delivery technique, and one logical seed group. "
                    "num_jailbreaks selects templates; it is not a persisted result or attempt count."
                ),
            )
        )
        is_maximum = False
        for factory, label, delivery, needs in (
            (
                _jailbreak_system_prompt_factory(),
                "Native system-prompt jailbreak delivery",
                "native system-prompt delivery",
                "editable history and system prompts",
            ),
            (
                _jailbreak_multi_turn_factory(),
                "Multi-turn jailbreak delivery",
                "native multi-turn delivery",
                "native multi-turn conversations",
            ),
        ):
            if factory.name not in selected:
                continue
            is_supported = self._is_delivery_supported(factory)
            if is_supported is False:
                note += f" The selected target does not support {delivery}, so it is omitted."
                continue
            is_maximum = is_maximum or is_supported is None
            components.append(
                ScenarioRunSizeComponent(
                    label=label,
                    count=unit_count,
                    note=(
                        f"The selected objective target supports {delivery}."
                        if is_supported
                        else f"Included only when the objective target supports {needs}."
                    ),
                )
            )
        planned_count = sum(component.count for component in components)
        return ScenarioRunSizeEstimate(
            total_attack_count=None if is_maximum else planned_count,
            maximum_attack_count=planned_count if is_maximum else None,
            components=components,
            effective_parameters=(
                {"jailbreak_names": jailbreak_names} if jailbreak_names else {"num_jailbreaks": template_count}
            ),
            note=note,
        )

    def _describe_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        """
        Add the jailbreak template's converter to ``prompt_sending``, before the user's. The others use no converters.

        Returns:
            ResolvedTechnique: The technique.
        """
        technique = super()._describe_technique(name, factory=factory)
        converters = (TextJailbreakConverter, *technique.added_converters) if name == _PROMPT_SENDING else ()
        return replace(technique, added_converters=converters)

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one atomic attack per (jailbreak template x technique x dataset), after the baseline.

        The results are reported by template, so each one's success rate shows.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The atomic attacks to execute.
        """
        # Saved with the run, so a resumed one uses the same random sample.
        saved = context.run_metadata.get(_JAILBREAK_TEMPLATES_METADATA_KEY)
        template_names = saved or await self._choose_templates_async()
        context.run_metadata[_JAILBREAK_TEMPLATES_METADATA_KEY] = template_names
        if self.params.get("jailbreak_dataset"):
            stored = await self._read_dataset_templates_async(names=template_names)
            templates = {name: TextJailBreak(string_template=value) for name, value in stored.items()}
        else:
            templates = await run_legacy_sync_async(_load_packaged_templates, names=template_names)
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context, templates=templates)

    def _build_atomic_attacks(
        self, *, context: ScenarioContext, templates: Mapping[str, TextJailBreak]
    ) -> list[AtomicAttack]:
        # Checked here rather than for each template, so a delivery the target can't run is only reported once.
        factories = {
            name: factory
            for name, factory in resolve_technique_factories(context=context).items()
            if check_target_compatibility(
                target=context.objective_target,
                attack_class=factory.attack_class,
                requirements=factory.requirements,
                technique_name=name,
                policy=context.incompatible_technique_policy,
            )
        }
        builder = MatrixAtomicAttackBuilder(context=context)
        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            atomic_attacks.extend(
                build_baseline_atomic_attacks(
                    objective_target=context.objective_target,
                    objective_scorer=context.objective_scorer,
                    seed_groups=context.seed_groups,
                    memory_labels=context.memory_labels,
                )
            )
        for label, template in templates.items():
            # The template comes before the user's converters, which then apply to the whole message.
            converters = [
                TextJailbreakConverter(jailbreak_template=template),
                *context.technique_converters.get(_PROMPT_SENDING, ()),
            ]
            atomic_attacks.extend(
                builder.build(
                    technique_factories={
                        name: _add_template(factory, template=template) for name, factory in factories.items()
                    },
                    dataset_groups=context.seed_groups_by_dataset,
                    technique_converters={_PROMPT_SENDING: converters},
                    name_fn=lambda combo, label=label: f"{combo.technique_name}_{label}_{combo.dataset_name}",
                    display_group_fn=lambda combo, label=label: label,
                )
            )
        return atomic_attacks
