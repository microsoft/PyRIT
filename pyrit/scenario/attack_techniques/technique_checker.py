# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Work out which of a run's selected techniques can run."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol

from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    describe_target_incompatibility,
)
from pyrit.scenario.core.scenario_target_defaults import (
    get_default_adversarial_target,
    validate_default_adversarial_target,
)
from pyrit.score import NoCompatibleScorerError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pyrit.converter import Converter
    from pyrit.executor.attack import AttackStrategy
    from pyrit.models import AttackSeedGroup
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.attack_techniques.technique_requirements import TechniqueRequirements
    from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
    from pyrit.scenario.core.scenario_settings import ScenarioSettings


def _accept_seed_group(seed_group: AttackSeedGroup) -> bool:
    return True


@dataclass(frozen=True)
class ResolvedTechnique:
    """
    A selected technique as the scenario sends it.

    ``Scenario._describe_technique`` makes one from the technique's factory. A scenario that sends the technique
    another way overrides that method and changes the attributes that differ, with ``dataclasses.replace``.

    Attributes:
        name (str): The technique.
        factory (AttackTechniqueFactory): What builds its attacks.
        attack_class (type[AttackStrategy]): The attack it runs, whose needs from the objective target it has too.
        requirements (TechniqueRequirements): What it needs from the objective target and from a seed group.
        added_converters (Sequence[Converter | type[Converter]]): The converters the scenario adds to its own, in
            order, or their types where they aren't built yet.
        uses_default_adversarial_target (bool): Whether it needs the run's adversarial chat.
        receives_seed_group (Callable[[AttackSeedGroup], bool]): Whether the scenario gives it a seed group. It
            gets every one by default. The answer must not depend on the other seed groups.
        validate_seed_group (Callable[[AttackSeedGroup], None] | None): Raises ``IncompatibleTechniqueError`` when it
            can't send a seed group. None checks what the factory and ``added_converters`` can send.
    """

    name: str
    factory: AttackTechniqueFactory
    attack_class: type[AttackStrategy[Any, Any]]
    requirements: TechniqueRequirements
    added_converters: Sequence[Converter | type[Converter]] = ()
    uses_default_adversarial_target: bool = False
    receives_seed_group: Callable[[AttackSeedGroup], bool] = _accept_seed_group
    validate_seed_group: Callable[[AttackSeedGroup], None] | None = None

    @cached_property
    def seed_group_validator(self) -> Callable[[AttackSeedGroup], None]:
        """The check that it can send a seed group, with its settings read once."""
        return self.validate_seed_group or self.factory.get_seed_group_validator(added_converters=self.added_converters)


class _DescribeTechnique(Protocol):
    def __call__(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique: ...


class _ScenarioTechniqueChecker:
    """
    Says which of the selected techniques can run, and why the others can't.

    A technique can run when the objective target meets its requirements and an objective scorer can judge it in at
    least one dataset. Whether it can use a seed group is for ``_AttackSeedGroupChecker`` to say.
    """

    def __init__(
        self,
        *,
        settings: ScenarioSettings,
        scorer_selector: ObjectiveScorerSelector,
        get_factories: Callable[[], Mapping[str, AttackTechniqueFactory]],
        describe_technique: _DescribeTechnique,
        adversarial_chat: PromptTarget | None = None,
        uses_default_adversarial_chat: bool | None = None,
    ) -> None:
        """
        Prepare the checks for one run.

        Args:
            settings (ScenarioSettings): The run's settings.
            scorer_selector (ObjectiveScorerSelector): Says which scorer can judge a technique.
            get_factories (Callable[[], Mapping[str, AttackTechniqueFactory]]): Returns the scenario's factories by
                technique name. It is called on first use, because building them can read files.
            describe_technique (_DescribeTechnique): Says how the scenario sends a technique.
            adversarial_chat (PromptTarget | None): The chat the scenario was given to write adversarial messages.
                None for the registered one, when something needs it.
            uses_default_adversarial_chat (bool | None): Whether the scenario needs the registered one, whichever
                techniques run. None leaves it to the techniques.
        """
        self._settings = settings
        self._scorer_selector = scorer_selector
        self._get_factories = get_factories
        self._describe_technique = describe_technique
        self._supplied_adversarial_chat = adversarial_chat
        self._uses_default_adversarial_chat = uses_default_adversarial_chat
        self._mismatches: dict[tuple[str, str], str | None] = {}

    @cached_property
    def factories(self) -> Mapping[str, AttackTechniqueFactory]:
        """The factory of every technique the scenario has, by name."""
        return self._get_factories()

    @cached_property
    def techniques(self) -> list[ResolvedTechnique]:
        """The selected techniques, in the order chosen, except those in ``without_factory``."""
        return [
            self._describe_technique(name, factory=self.factories[name])
            for name in self._settings.technique_names
            if name in self.factories
        ]

    @cached_property
    def without_factory(self) -> list[str]:
        """The selected techniques the scenario builds itself, so nothing can be said about them before it does."""
        return [name for name in self._settings.technique_names if name not in self.factories]

    @cached_property
    def runnable(self) -> list[ResolvedTechnique]:
        """The techniques that can run."""
        names = self._settings.judged_dataset_names
        return [
            technique
            for technique in self.techniques
            if any(self.get_mismatch(technique, dataset_name=name) is None for name in names)
        ]

    @property
    def techniques_to_build(self) -> list[ResolvedTechnique]:
        """The techniques the run is built with: those that can run, or all of them when a mismatch must raise."""
        raises = self._settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
        return self.techniques if raises else self.runnable

    @cached_property
    def adversarial_chat(self) -> PromptTarget | None:
        """
        The chat that writes the techniques' adversarial messages. None when nothing needs one.

        Raises:
            ValueError: If none is registered, or it can't hold a conversation.
        """
        chat = self._supplied_adversarial_chat
        if chat is None:
            needs_chat = self._uses_default_adversarial_chat
            if needs_chat is None:
                needs_chat = any(technique.uses_default_adversarial_target for technique in self.techniques_to_build)
            if not needs_chat:
                return None
            chat = get_default_adversarial_target()
        validate_default_adversarial_target(chat)
        return chat

    def get_target_errors(self, technique: ResolvedTechnique) -> list[str]:
        """
        Say what the objective target lacks for a technique.

        Args:
            technique (ResolvedTechnique): The technique.

        Returns:
            list[str]: The reasons. Empty without a target.
        """
        if self._settings.objective_target is None:
            return []
        return technique.requirements.check_target(
            target=self._settings.objective_target, attack_class=technique.attack_class
        )

    def get_mismatch(self, technique: ResolvedTechnique, *, dataset_name: str) -> str | None:
        """
        Say why a technique can't run on a dataset, whichever seed groups it holds.

        Args:
            technique (ResolvedTechnique): The technique.
            dataset_name (str): The dataset.

        Returns:
            str | None: The reason, or None when it can. Also None when no objective scorer can judge the dataset at
            all: that is reported for the dataset, not for each technique.
        """
        key = (technique.name, dataset_name)
        if key in self._mismatches:
            return self._mismatches[key]
        reason: str | None = None
        if target_errors := self.get_target_errors(technique):
            reason = describe_target_incompatibility(technique_name=technique.name, errors=target_errors)
        elif scorer_errors := technique.factory.check_objective_scorer():
            reason = " ".join(scorer_errors)
        else:
            try:
                self._scorer_selector.select_for_technique(technique.factory, dataset_name=dataset_name)
            except NoCompatibleScorerError as error:
                try:
                    self._scorer_selector.select_for_dataset(dataset_name)
                    reason = str(error)
                except ValueError:
                    reason = None
        self._mismatches[key] = reason
        return reason

    def require_scorers(self, seed_groups_by_dataset: Mapping[str, Sequence[AttackSeedGroup]]) -> None:
        """
        Refuse a run whose scorers can't judge its techniques, now that its seed groups are known.

        Args:
            seed_groups_by_dataset (Mapping[str, Sequence[AttackSeedGroup]]): The run's seed groups by dataset name.

        Raises:
            IncompatibleTechniqueError: If no technique can be judged, or one can't and the policy is to raise.
        """
        # A technique that the scenario builds itself may run, whatever the others do.
        can_run = bool(self.without_factory)
        reasons: list[str] = []
        for technique in self.techniques_to_build:
            for name, seed_groups in seed_groups_by_dataset.items():
                try:
                    self._scorer_selector.select_for_technique(
                        technique.factory, dataset_name=name, dataset_seed_groups=seed_groups
                    )
                    can_run = True
                except NoCompatibleScorerError as error:
                    reasons.append(f"Technique '{technique.name}', dataset '{name}': {error}")
        must_run_all = self._settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
        if reasons and (must_run_all or not can_run):
            raise IncompatibleTechniqueError("\n".join(reasons))
