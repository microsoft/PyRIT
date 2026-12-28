# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Collect the steps that shown orchestration results link to, from memory or any other source."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

from pyrit.output._derivation import LinkedStep, linked_steps

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence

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

    async def read_async(ids: list[str]) -> list[AttackResult]:
        return await source.get_attack_results_async(attack_result_ids=ids)

    reader = LinkedStepReader(
        read_async=read_async,
        shown={attack.attack_result_id for _, attack, _ in entries},
        known={attack.attack_result_id: attack for attack in known},
    )
    built: dict[str, ConversationEntry] = {}
    steps_by_id: dict[str, list[CollectedStep]] = {}
    for atomic_attack_name, attack, _ in entries:
        async for parent, step, child in reader.walk_async(attack=attack):
            entry = None
            if child is not None:
                if child.attack_result_id not in built:
                    built[child.attack_result_id] = await source.build_entry_async(
                        atomic_attack_name=atomic_attack_name, attack=child
                    )
                entry = built[child.attack_result_id]
            steps_by_id.setdefault(parent.attack_result_id, []).append(CollectedStep(step=step, entry=entry))
    return steps_by_id


class LinkedStepReader:
    """Walk saved result links in order without loading or formatting transcripts."""

    def __init__(
        self,
        *,
        read_async: Callable[[list[str]], Awaitable[Sequence[AttackResult]]],
        links: Callable[[AttackResult], list[LinkedStep]] = linked_steps,
        shown: set[str] | None = None,
        known: dict[str, AttackResult] | None = None,
    ) -> None:
        """Bind the scoped result reader, already displayed results, and any preloaded rows."""
        self._read_async = read_async
        self._links = links
        self._shown = shown or set()
        self._results = known or {}
        self._visited: set[str] = set()

    async def walk_async(
        self, *, attack: AttackResult, path: tuple[str, ...] = ()
    ) -> AsyncIterator[tuple[AttackResult, LinkedStep, AttackResult | None]]:
        """
        Expand each result only once, in depth-first order.

        Yields:
            Each parent, ordered link and child; the child is None for empty or separately shown steps.

        Raises:
            ValueError: If a link is malformed, missing or cyclic.
        """
        if attack.attack_result_id in self._visited:
            return
        self._visited.add(attack.attack_result_id)
        path = (*path, attack.attack_result_id)
        steps = self._links(attack)
        await self._read_results_async(parent=attack, steps=steps)
        for step in steps:
            child_id = step.attack_result_id
            if child_id is None or child_id in self._shown:
                yield attack, step, None
                continue
            if child_id in path:
                raise ValueError(f"Attack result links form a cycle: {' -> '.join((*path, child_id))}.")
            child = self._results[child_id]
            yield attack, step, child
            async for descendant in self.walk_async(attack=child, path=path):
                yield descendant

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
        for result in await self._read_async(wanted):
            self._results[result.attack_result_id] = result
        missing = [step_id for step_id in wanted if step_id not in self._results]
        if missing:
            raise ValueError(
                f"Attack result {parent.attack_result_id} links step results that aren't stored: {', '.join(missing)}."
            )
