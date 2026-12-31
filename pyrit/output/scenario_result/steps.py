# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Collect the steps that shown orchestration results link to, from memory or any other source."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

from pyrit.output._derivation import LinkedStep, linked_steps

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pyrit.models import AttackResult
    from pyrit.output.scenario_result.json import ConversationEntry


class LinkedResultSource(Protocol):
    """Where linked step results and their conversations are read: memory for the SDK, REST for the CLI."""

    async def get_attack_results_async(self, *, attack_result_ids: list[str]) -> list[AttackResult]:
        """Return the stored results among these IDs; IDs that aren't stored are left out."""
        ...

    async def build_entry_async(self, *, atomic_attack_name: str, attack: AttackResult) -> ConversationEntry:
        """Read one step's conversation and build its report entry."""
        ...


class CollectedStep(NamedTuple):
    """One linked step and, when it's shown under its parent, its conversation entry."""

    step: LinkedStep
    #: None when the step has no stored result or its result is already shown as its own conversation.
    entry: ConversationEntry | None


async def collect_linked_steps_async(
    *, entries: list[ConversationEntry], source: LinkedResultSource, known: Iterable[AttackResult] = ()
) -> dict[str, list[CollectedStep]]:
    """
    Follow the step links of the shown results, at every level, keeping each step's recorded position.

    Results are followed by their recorded links, not by an empty conversation ID, since an errored compound
    attack keeps its links but gets a conversation ID of its own. A step whose result is shared by several
    parents appears under each; its conversation is read once. A step already shown as its own conversation
    isn't repeated, and a step with no stored result keeps its place and status.

    Args:
        entries (list[ConversationEntry]): The shown conversation entries.
        source (LinkedResultSource): Where to read the linked results and their conversations.
        known (Iterable[AttackResult]): Results already loaded, such as the scenario result's own, which are
            used instead of reading them again. Defaults to none.

    Returns:
        dict[str, list[CollectedStep]]: Each linking result's steps, in step order, keyed by its attack ID.

    Raises:
        ValueError: If a result links a step result that isn't stored, links form a cycle, or a result's step
            links are malformed.
    """
    collector = _StepCollector(
        source=source,
        shown={attack.attack_result_id for _, attack, _ in entries},
        known={attack.attack_result_id: attack for attack in known},
    )
    for atomic_attack_name, attack, _ in entries:
        await collector.visit_async(
            atomic_attack_name=atomic_attack_name, attack=attack, path=(attack.attack_result_id,)
        )
    return collector.steps_by_id


class _StepCollector:
    """Walks step links depth first, reading each result and conversation once."""

    def __init__(self, *, source: LinkedResultSource, shown: set[str], known: dict[str, AttackResult]) -> None:
        self._source = source
        self._shown = shown
        self._results = known
        self._entries: dict[str, ConversationEntry] = {}
        self.steps_by_id: dict[str, list[CollectedStep]] = {}

    async def visit_async(self, *, atomic_attack_name: str, attack: AttackResult, path: tuple[str, ...]) -> None:
        if attack.attack_result_id in self.steps_by_id:
            return
        steps = linked_steps(attack)
        if not steps:
            return
        await self._read_results_async(parent=attack, steps=steps)
        collected: list[CollectedStep] = []
        children: list[AttackResult] = []
        for step in steps:
            child_id = step.attack_result_id
            if child_id is None or child_id in self._shown:
                collected.append(CollectedStep(step=step, entry=None))
                continue
            if child_id in path:
                raise ValueError(f"Attack result links form a cycle: {' -> '.join((*path, child_id))}.")
            if child_id not in self._entries:
                self._entries[child_id] = await self._source.build_entry_async(
                    atomic_attack_name=atomic_attack_name, attack=self._results[child_id]
                )
            collected.append(CollectedStep(step=step, entry=self._entries[child_id]))
            children.append(self._results[child_id])
        self.steps_by_id[attack.attack_result_id] = collected
        for child in children:
            await self.visit_async(
                atomic_attack_name=atomic_attack_name, attack=child, path=(*path, child.attack_result_id)
            )

    async def _read_results_async(self, *, parent: AttackResult, steps: list[LinkedStep]) -> None:
        wanted = sorted(
            {
                step.attack_result_id
                for step in steps
                if step.attack_result_id is not None
                and step.attack_result_id not in self._shown
                and step.attack_result_id not in self._results
            }
        )
        if not wanted:
            return
        for result in await self._source.get_attack_results_async(attack_result_ids=wanted):
            self._results[result.attack_result_id] = result
        missing = [step_id for step_id in wanted if step_id not in self._results]
        if missing:
            raise ValueError(
                f"Attack result {parent.attack_result_id} links step results that aren't stored: {', '.join(missing)}."
            )
