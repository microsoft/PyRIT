# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
import uuid
from typing import Any

import pytest

from pyrit.models import AttackOutcome, AttackResult, DecompositionResultMetadata
from pyrit.output.scenario_result.json import ConversationEntry
from pyrit.output.scenario_result.steps import CollectedStep, collect_linked_steps_async


class _FakeLinkedResultSource:
    """A ``LinkedResultSource`` over stored results, recording what it reads."""

    def __init__(self, *stored: AttackResult) -> None:
        self._stored = {attack.attack_result_id: attack for attack in stored}
        self.read_ids: list[str] = []
        self.built_ids: list[str] = []

    async def get_attack_results_async(self, *, attack_result_ids: list[str]) -> list[AttackResult]:
        self.read_ids.extend(attack_result_ids)
        return [self._stored[result_id] for result_id in attack_result_ids if result_id in self._stored]

    async def build_entry_async(self, *, atomic_attack_name: str, attack: AttackResult) -> ConversationEntry:
        self.built_ids.append(attack.attack_result_id)
        return atomic_attack_name, attack, []


def _attack(*, links: Any = None, metadata: dict[str, Any] | None = None) -> AttackResult:
    if links is not None:
        metadata = {"child_attack_result_ids": links}
    return AttackResult(
        conversation_id=str(uuid.uuid4()), objective="objective", outcome=AttackOutcome.SUCCESS, metadata=metadata or {}
    )


def _sequence(*children: AttackResult) -> AttackResult:
    return _attack(links=[child.attack_result_id for child in children])


def _shown(*attacks: AttackResult) -> list[ConversationEntry]:
    return [("sequence", attack, []) for attack in attacks]


def _step_ids(steps: list[CollectedStep]) -> list[tuple[int, str | None, str | None]]:
    """Each step's position, linked result, and the result its shown entry holds, if any."""
    return [
        (
            collected.step.index,
            collected.step.attack_result_id,
            collected.entry[1].attack_result_id if collected.entry else None,
        )
        for collected in steps
    ]


async def test_collect_linked_steps_async_uses_known_results_without_reading_them_again() -> None:
    child = _attack()
    parent = _sequence(child)
    source = _FakeLinkedResultSource()

    steps_by_id = await collect_linked_steps_async(entries=_shown(parent), source=source, known=[parent, child])

    assert _step_ids(steps_by_id[parent.attack_result_id]) == [(1, child.attack_result_id, child.attack_result_id)]
    assert source.read_ids == []


async def test_collect_linked_steps_async_does_not_repeat_a_step_shown_as_its_own_conversation() -> None:
    child = _attack()
    parent = _sequence(child)
    source = _FakeLinkedResultSource(child)

    steps_by_id = await collect_linked_steps_async(entries=_shown(parent, child), source=source)

    assert _step_ids(steps_by_id[parent.attack_result_id]) == [(1, child.attack_result_id, None)]
    assert source.built_ids == []


async def test_collect_linked_steps_async_shows_a_shared_step_under_each_parent() -> None:
    child = _attack()
    first, second = _sequence(child), _sequence(child)
    source = _FakeLinkedResultSource(child)

    steps_by_id = await collect_linked_steps_async(entries=_shown(first, second), source=source)

    for parent in (first, second):
        assert _step_ids(steps_by_id[parent.attack_result_id]) == [(1, child.attack_result_id, child.attack_result_id)]
    assert source.built_ids == [child.attack_result_id]


async def test_collect_linked_steps_async_raises_for_a_linked_result_that_is_not_stored() -> None:
    stored = _attack()
    parent = _attack(links=[stored.attack_result_id, "never-stored"])

    with pytest.raises(
        ValueError,
        match=re.escape(f"Attack result {parent.attack_result_id} links step results that aren't stored: never-stored"),
    ):
        await collect_linked_steps_async(entries=_shown(parent), source=_FakeLinkedResultSource(stored))


async def test_collect_linked_steps_async_raises_for_a_link_cycle() -> None:
    first_id, second_id = str(uuid.uuid4()), str(uuid.uuid4())
    first = AttackResult(
        attack_result_id=first_id, conversation_id="", objective="o", metadata={"child_attack_result_ids": [second_id]}
    )
    second = AttackResult(
        attack_result_id=second_id, conversation_id="", objective="o", metadata={"child_attack_result_ids": [first_id]}
    )
    parent = _sequence(first)

    with pytest.raises(ValueError, match="links form a cycle"):
        await collect_linked_steps_async(entries=_shown(parent), source=_FakeLinkedResultSource(first, second))


@pytest.mark.parametrize("links", ["not-a-list", ["ok", ""], ["ok", 3]], ids=["not_a_list", "empty_id", "not_a_str"])
async def test_collect_linked_steps_async_raises_for_malformed_child_links(links: Any) -> None:
    parent = _attack(links=links)

    with pytest.raises(
        ValueError, match=f"Attack result {parent.attack_result_id} has malformed child_attack_result_ids"
    ):
        await collect_linked_steps_async(entries=_shown(parent), source=_FakeLinkedResultSource())


async def test_collect_linked_steps_async_raises_for_malformed_decomposition_metadata() -> None:
    parent = _attack(metadata={DecompositionResultMetadata.METADATA_KEY: {"not_a_field": True}})

    with pytest.raises(ValueError, match=f"Attack result {parent.attack_result_id} has invalid decomposition metadata"):
        await collect_linked_steps_async(entries=_shown(parent), source=_FakeLinkedResultSource())
