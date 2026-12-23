# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import apply_defaults, print_deprecation_message
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.converter import TextJailbreakConverter
from pyrit.datasets import TextJailBreak
from pyrit.executor.attack import MultiPromptSendingAttack, PromptSendingAttack
from pyrit.models import (
    AttackTechniqueSeedGroup,
    BoundedDatasetSize,
    Parameter,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    SeedGroupRequirements,
    SeedPrompt,
)
from pyrit.prompt_target import CapabilityName, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    build_baseline_atomic_attack,
    resolve_technique_factories,
)
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.technique_requirements import (
    IncompatibleTechniquePolicy,
    TechniqueRequirements,
    check_target_compatibility,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.converter import Converter
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)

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
    and the default set. The per-run system framing (which template to deliver) is attached in
    ``_build_atomic_attacks_async`` via ``_build_system_prompt_factory``, because the framing text is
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


def _extra_default_factories() -> dict[str, AttackTechniqueFactory]:
    """Return the scenario-local delivery technique factories keyed by name."""
    return {
        _PROMPT_SENDING: _prompt_sending_factory(),
        _JAILBREAK_SYSTEM_PROMPT: _jailbreak_system_prompt_factory(),
        _JAILBREAK_MULTI_TURN: _jailbreak_multi_turn_factory(),
    }


@cache
def _build_jailbreak_technique() -> type[ScenarioTechnique]:
    """
    Build the Jailbreak technique class from its scenario-owned delivery methods.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    return AttackTechniqueRegistry.build_technique_class_from_factories(  # type: ignore[return-value, ty:invalid-explicit-return]
        class_name="JailbreakTechnique",
        factories=list(_extra_default_factories().values()),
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
      explicit ``jailbreak_names`` set).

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
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return ["harmbench"]

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the run-configurable parameters this scenario accepts (CLI / config file).

        Returns:
            list[Parameter]: The jailbreak-template selectors (``num_jailbreaks``, ``jailbreak_names``)
            and the deprecated ``num_jailbreak_attempts`` repeat count.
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
                    "Explicit jailbreak template file names to run (e.g. aim.yaml dan_11.yaml). "
                    "When omitted, a random sample is drawn. Mutually exclusive with num_jailbreaks."
                ),
                param_type=list[str],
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

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the jailbreak scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Scorer for detecting successful jailbreaks
                (non-refusal). If not provided, defaults to an inverted refusal scorer.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        # Resolved lazily at build time (from the run parameter bag) and cached so the same
        # template set feeds both attack construction and the persisted metadata.
        self._resolved_jailbreaks: list[str] = []

        technique_class = _build_jailbreak_technique()

        super().__init__(
            version=self.VERSION,
            technique_class=technique_class,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in ["harmbench"]], max_per_dataset="all", max_total=4
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def _resolve_scenario_techniques(self, *, scenario_techniques: Any) -> list[ScenarioTechnique]:
        """
        Resolve techniques while rejecting stale or incompatible enum members.

        Args:
            scenario_techniques (Any): Requested Jailbreak technique members.

        Returns:
            list[ScenarioTechnique]: Compatible concrete techniques.

        Raises:
            ValueError: If a caller supplies members from an older or different
                technique enum.
        """
        if scenario_techniques:
            incompatible = [item for item in scenario_techniques if not isinstance(item, self._technique_class)]
            if incompatible:
                values = [getattr(item, "value", repr(item)) for item in incompatible]
                raise ValueError(
                    "Jailbreak received stale or incompatible techniques "
                    f"{values}. Select 'prompt_sending', 'jailbreak_system_prompt', or 'jailbreak_multi_turn'."
                )
        return super()._resolve_scenario_techniques(scenario_techniques=scenario_techniques)

    async def _resolve_templates_async(self) -> list[str]:
        """
        Resolve the jailbreak templates for this run, replaying the persisted set on resume.

        On a fresh run this reads the run parameters: an explicit ``jailbreak_names`` set or a random
        ``num_jailbreaks`` sample (defaulting to a small random draw when neither is given). On resume
        the originally chosen set is read back from the stored ``ScenarioResult`` metadata so a random
        sample isn't redrawn (which would diverge from the persisted attacks).

        Returns:
            list[str]: The jailbreak template file names to run.
        """
        if self._scenario_result_id is not None:
            stored = await self._memory.get_scenario_results_async(scenario_result_ids=[self._scenario_result_id])
            if stored:
                persisted = (stored[0].metadata or {}).get(_JAILBREAK_TEMPLATES_METADATA_KEY)
                if persisted:
                    return list(persisted)

        # ``_validate_runtime_configuration`` already checked the selection.
        return list(self.params.get("jailbreak_names") or []) or await run_legacy_sync_async(
            TextJailBreak.get_jailbreak_templates,
            num_templates=self.params.get("num_jailbreaks") or _DEFAULT_NUM_JAILBREAKS,
        )

    def _validate_runtime_configuration(self) -> None:
        """
        Reject a template selection the run can't use, before readiness or launch reads any dataset.

        Raises:
            ValueError: If both ``num_jailbreaks`` and ``jailbreak_names`` are provided, if
                ``jailbreak_names`` contains an unknown template, or if ``num_jailbreaks`` is more than
                there are.
        """
        super()._validate_runtime_configuration()
        jailbreak_names = self.params.get("jailbreak_names") or []
        num_jailbreaks = self.params.get("num_jailbreaks") or 0
        if jailbreak_names and num_jailbreaks:
            raise ValueError(
                "Please provide only one of `num_jailbreaks` (random selection)"
                " or `jailbreak_names` (specific selection)."
            )
        available = set(TextJailBreak.get_jailbreak_templates())
        diff = set(jailbreak_names) - available
        if diff:
            raise ValueError(f"Error: could not find templates `{diff}`!")
        if num_jailbreaks > len(available):
            raise ValueError(f"num_jailbreaks ({num_jailbreaks}) is more than the {len(available)} templates.")

    def _build_initial_scenario_metadata(self) -> dict[str, Any]:
        """
        Persist the resolved jailbreak templates alongside the base scenario metadata.

        Returns:
            dict[str, Any]: The base metadata plus the resolved jailbreak template set.
        """
        metadata = super()._build_initial_scenario_metadata()
        metadata[_JAILBREAK_TEMPLATES_METADATA_KEY] = list(self._resolved_jailbreaks)
        return metadata

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        """
        Estimate the template axis for one trial, preserving the target capability caveat.

        Returns:
            ScenarioRunSizeEstimate: Conditional target-aware estimate.

        Raises:
            ValueError: If a capability-gated delivery cannot run on the selected target
                under the active compatibility policy.
        """
        seed_group_count, datasets = await self._get_dataset_size_for_estimate_async(budget=budget)
        template_count = len(self.params.get("jailbreak_names") or []) or (
            self.params.get("num_jailbreaks") or _DEFAULT_NUM_JAILBREAKS
        )
        technique_names = {technique.value for technique in self._scenario_techniques}
        converter_count = len(technique_names - {_JAILBREAK_SYSTEM_PROMPT, _JAILBREAK_MULTI_TURN})
        system_delivery_selected = _JAILBREAK_SYSTEM_PROMPT in technique_names
        system_delivery_supported = (
            not _jailbreak_system_prompt_factory().requirements.check_target(
                target=self._objective_target, attack_class=PromptSendingAttack
            )
            if system_delivery_selected and self._objective_target is not None
            else None
        )
        multi_turn_selected = _JAILBREAK_MULTI_TURN in technique_names
        multi_turn_supported = (
            not _jailbreak_multi_turn_factory().requirements.check_target(
                target=self._objective_target, attack_class=MultiPromptSendingAttack
            )
            if multi_turn_selected and self._objective_target is not None
            else None
        )
        has_compatible_technique = (
            converter_count > 0
            or (system_delivery_selected and system_delivery_supported is not False)
            or (multi_turn_selected and multi_turn_supported is not False)
        )
        if (
            system_delivery_selected
            and system_delivery_supported is False
            and (
                not has_compatible_technique or self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
            )
        ):
            raise ValueError(
                "Technique 'jailbreak_system_prompt' requires an objective target with editable history "
                "and system-prompt support."
            )
        if (
            multi_turn_selected
            and multi_turn_supported is False
            and (
                not has_compatible_technique or self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
            )
        ):
            raise ValueError(
                "Technique 'jailbreak_multi_turn' requires an objective target with native multi-turn support."
            )

        components: list[ScenarioRunSizeComponent] = []
        if self._include_baseline:
            components.append(
                ScenarioRunSizeComponent(
                    label="Baseline",
                    count=seed_group_count,
                    is_baseline=True,
                )
            )
        components.append(
            ScenarioRunSizeComponent(
                label="Inline jailbreak delivery",
                count=seed_group_count * template_count * converter_count,
                note=(
                    "Each planned unit is one template, one selected delivery technique, and one logical seed group. "
                    "num_jailbreaks selects templates; it is not a persisted result or attempt count."
                ),
            )
        )
        if system_delivery_selected and system_delivery_supported is not False:
            components.append(
                ScenarioRunSizeComponent(
                    label="Native system-prompt jailbreak delivery",
                    count=seed_group_count * template_count,
                    note=(
                        "The selected objective target supports native system-prompt delivery."
                        if system_delivery_supported is True
                        else "Included only when the objective target supports editable history and system prompts."
                    ),
                )
            )
        if multi_turn_selected and multi_turn_supported is not False:
            components.append(
                ScenarioRunSizeComponent(
                    label="Multi-turn jailbreak delivery",
                    count=seed_group_count * template_count,
                    note=(
                        "The selected objective target supports native multi-turn delivery."
                        if multi_turn_supported is True
                        else "Included only when the objective target supports native multi-turn conversations."
                    ),
                )
            )

        capability_gated_labels = {
            "Native system-prompt jailbreak delivery",
            "Multi-turn jailbreak delivery",
        }
        target_agnostic_count = sum(
            component.count for component in components if component.label not in capability_gated_labels
        )
        planned_count = sum(component.count for component in components)
        baseline_explanation = (
            f" Baseline adds one unit per selected seed group ({seed_group_count} per trial)."
            if self._include_baseline
            else " Baseline is disabled."
        )
        formula = (
            f"{template_count} template(s) x {seed_group_count} selected logical seed group(s) x "
            f"{converter_count} selected target-agnostic technique(s) "
            f"= {seed_group_count * template_count * converter_count} planned unit(s) per trial."
        )
        estimated_attack_count = (
            None
            if (system_delivery_selected and system_delivery_supported is None)
            or (multi_turn_selected and multi_turn_supported is None)
            else planned_count
        )
        if estimated_attack_count is None:
            if converter_count == 0:
                required_delivery = (
                    "native system-prompt and multi-turn delivery"
                    if system_delivery_selected and multi_turn_selected
                    else ("native system-prompt delivery" if system_delivery_selected else "native multi-turn delivery")
                )
                capability_note = (
                    f" The selected technique requires {required_delivery}; incompatible targets cannot run it."
                )
            else:
                gated_delivery = (
                    "native system-prompt and multi-turn deliveries are supported"
                    if system_delivery_selected and multi_turn_selected
                    else (
                        "native system-prompt delivery is supported"
                        if system_delivery_selected
                        else "native multi-turn delivery is supported"
                    )
                )
                capability_note = (
                    f" Budget per trial: up to {target_agnostic_count} planned units for target-agnostic delivery; "
                    f"{planned_count} when {gated_delivery}."
                )
        elif system_delivery_selected and system_delivery_supported is True:
            capability_note = " The selected target supports the native system-prompt component."
        elif system_delivery_selected:
            capability_note = " The selected target does not support native system-prompt delivery, so it is omitted."
        elif multi_turn_selected and multi_turn_supported is True:
            capability_note = " The selected target supports the native multi-turn component."
        elif multi_turn_selected:
            capability_note = " The selected target does not support native multi-turn delivery, so it is omitted."
        else:
            capability_note = ""
        jailbreak_names = self.params.get("jailbreak_names") or []
        effective_parameters: dict[str, int | list[str]] = {}
        if jailbreak_names:
            effective_parameters["jailbreak_names"] = list(jailbreak_names)
        else:
            effective_parameters["num_jailbreaks"] = template_count
        return ScenarioRunSizeEstimate(
            total_attack_count=estimated_attack_count,
            maximum_attack_count=planned_count if estimated_attack_count is None else None,
            components=components,
            datasets=datasets,
            effective_parameters=effective_parameters,
            note=f"{formula}{baseline_explanation}{capability_note}",
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one atomic attack per (technique x jailbreak template x dataset).

        ``prompt_sending`` delivers each jailbreak template as a ``TextJailbreakConverter`` so the
        objective is rendered inline into the template's ``{{prompt}}`` slot on the wire.
        ``jailbreak_system_prompt`` instead delivers the template as a native system prompt (no
        converter) with the objective sent as its own user turn, so it is only built when the
        objective target natively supports editable history and system prompts. Results group by
        jailbreak template so per-template ASR rolls up naturally.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The atomic attacks to execute.

        Raises:
            ValueError: If the scenario is not properly initialized, or if
                ``jailbreak_system_prompt`` is the only selected technique but the target cannot
                support it.
        """
        self._resolved_jailbreaks = await self._resolve_templates_async()
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context)

    def _build_atomic_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the synchronous template and delivery matrix off-loop.

        Returns:
            list[AtomicAttack]: The attacks for the selected templates and delivery methods.

        Raises:
            ValueError: If only system-prompt delivery is selected for an incompatible target.
        """
        technique_factories = resolve_technique_factories(
            context=context, extra_factories=self._get_readiness_factories()
        )
        technique_factories = {
            name: factory
            for name, factory in technique_factories.items()
            if check_target_compatibility(
                target=context.objective_target,
                attack_class=factory.attack_class,
                requirements=factory.requirements,
                technique_name=name,
                policy=context.incompatible_technique_policy,
            )
        }

        prompt_sending_factory = technique_factories.get(_PROMPT_SENDING)
        system_selected = _JAILBREAK_SYSTEM_PROMPT in technique_factories

        builder = MatrixAtomicAttackBuilder(
            objective_target=context.objective_target,
            objective_scorer=self._objective_scorer,
            scorer_requirements=context.objective_scorer_requirements,
            baseline_requirements=context.baseline_seed_group_requirements,
            memory_labels=context.memory_labels,
            incompatible_technique_policy=context.incompatible_technique_policy,
        )

        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            atomic_attacks.append(
                build_baseline_atomic_attack(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=list(context.seed_groups),
                    memory_labels=context.memory_labels,
                )
            )
        for template_file_name in self._resolved_jailbreaks:
            template_stem = Path(template_file_name).stem

            if prompt_sending_factory is not None:
                jailbreak_converter = TextJailbreakConverter(
                    jailbreak_template=TextJailBreak(template_file_name=template_file_name)
                )
                # Apply the jailbreak before any caller-supplied prompt_sending converters.
                technique_converters = {
                    _PROMPT_SENDING: [
                        jailbreak_converter,
                        *context.technique_converters.get(_PROMPT_SENDING, []),
                    ]
                }
                atomic_attacks.extend(
                    self._build_delivery_attacks(
                        builder=builder,
                        technique_factories={_PROMPT_SENDING: prompt_sending_factory},
                        technique_converters=technique_converters,
                        dataset_groups=context.seed_groups_by_dataset,
                        template_stem=template_stem,
                    )
                )

            if system_selected:
                system_factory = self._build_system_prompt_factory(template_file_name=template_file_name)
                atomic_attacks.extend(
                    self._build_delivery_attacks(
                        builder=builder,
                        technique_factories={_JAILBREAK_SYSTEM_PROMPT: system_factory},
                        technique_converters={},
                        dataset_groups=context.seed_groups_by_dataset,
                        template_stem=template_stem,
                    )
                )

            if _JAILBREAK_MULTI_TURN in technique_factories:
                framing = TextJailBreak(template_file_name=template_file_name).get_jailbreak_system_prompt()
                multi_turn_factory = AttackTechniqueFactory(
                    name=_JAILBREAK_MULTI_TURN,
                    attack_class=MultiPromptSendingAttack,
                    technique_tags=["multi_turn"],
                    requirements=_jailbreak_multi_turn_factory().requirements,
                    seed_technique=AttackTechniqueSeedGroup(
                        seeds=[SeedPrompt(value=framing, data_type="text", role="user", is_general_technique=True)],
                        prompt_placement="prepend",
                        append_objective_prompt=True,
                    ),
                )
                atomic_attacks.extend(
                    self._build_delivery_attacks(
                        builder=builder,
                        technique_factories={_JAILBREAK_MULTI_TURN: multi_turn_factory},
                        technique_converters={},
                        dataset_groups=context.seed_groups_by_dataset,
                        template_stem=template_stem,
                    )
                )
        return atomic_attacks

    def _build_delivery_attacks(
        self,
        *,
        builder: MatrixAtomicAttackBuilder,
        technique_factories: dict[str, AttackTechniqueFactory],
        technique_converters: dict[str, list[Converter]],
        dataset_groups: Mapping[str, list[AttackSeedGroup]],
        template_stem: str,
    ) -> list[AtomicAttack]:
        """
        Build the (technique x dataset) atomic attacks for a single jailbreak template.

        Args:
            builder (MatrixAtomicAttackBuilder): The shared matrix builder.
            technique_factories (dict[str, AttackTechniqueFactory]): Factories to build for this
                delivery path (either the converter techniques or the system-prompt technique).
            technique_converters (dict[str, list[Converter]]): Per-technique extra request converters
                (empty for the system-prompt delivery so the jailbreak is not double-applied).
            dataset_groups (Mapping[str, list[AttackSeedGroup]]): Seed groups keyed by dataset name.
            template_stem (str): The jailbreak template stem, used for naming and grouping.

        Returns:
            list[AtomicAttack]: The atomic attacks for this template and delivery path.
        """
        return builder.build(
            technique_factories=technique_factories,
            dataset_groups=dataset_groups,
            technique_converters=technique_converters,
            name_fn=lambda combo: f"{combo.technique_name}_{template_stem}_{combo.dataset_name}",
            display_group_fn=lambda combo: template_stem,
            include_baseline=False,
        )

    def _build_system_prompt_factory(self, *, template_file_name: str) -> AttackTechniqueFactory:
        """
        Build a ``jailbreak_system_prompt`` factory carrying a single template's framing.

        The template is rendered with an empty prompt so it is pure framing (persona setup) and
        attached as a ``role="system"`` technique seed. The objective is delivered separately as its
        own user turn when the matrix builder merges this technique into each objective seed group,
        so the framing never overwrites the objective.

        Args:
            template_file_name (str): The jailbreak template file name to deliver as a system prompt.

        Returns:
            AttackTechniqueFactory: A ``PromptSendingAttack`` factory whose system-role seed carries
            the rendered jailbreak framing.
        """
        framing = TextJailBreak(template_file_name=template_file_name).get_jailbreak_system_prompt()
        seed_technique = AttackTechniqueSeedGroup.from_system_prompt(framing)
        return AttackTechniqueFactory(
            name=_JAILBREAK_SYSTEM_PROMPT,
            attack_class=PromptSendingAttack,
            technique_tags=["single_turn"],
            seed_technique=seed_technique,
            requirements=_jailbreak_system_prompt_factory().requirements,
        )
