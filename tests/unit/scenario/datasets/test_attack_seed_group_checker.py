# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The checks of which seed groups a run can use, built directly, without a scenario."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import MagicMock

import pytest

from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    Refuses,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models import SeedGroupCheck as RequirementCheck
from pyrit.scenario import (
    AttackTechniqueFactory,
    DatasetConstraintError,
    IncompatibleTechniquePolicy,
    ResolvedTechnique,
    ScenarioRequirements,
    TechniqueRequirements,
)
from pyrit.scenario.attack_techniques.technique_checker import _ScenarioTechniqueChecker
from pyrit.scenario.core.scenario_settings import ScenarioSettings
from pyrit.scenario.datasets._attack_seed_group_checker import _AttackSeedGroupChecker, _SeedGroupCheck
from pyrit.scenario.datasets._attack_seed_group_selector import _AttackSeedGroupSelector
from pyrit.score import SubStringScorer

_NEEDS_PROMPT = SeedGroupRequirements(required_user_prompt=True)
_NEEDS_PROMPT_REASON = "A stored user prompt is required."
_SKIP, _RAISE = IncompatibleTechniquePolicy.SKIP, IncompatibleTechniquePolicy.RAISE
_NONE_CAN_USE = "No selected technique can use it. "


def _group(value: str, *, with_prompt: bool = False, **objective: Any) -> AttackSeedGroup:
    prompts = [SeedPrompt(value=f"{value} prompt", data_type="text", role="user")] if with_prompt else []
    return AttackSeedGroup(seeds=[SeedObjective(value=value, **objective), *prompts])


@dataclass(frozen=True)
class _Technique(ResolvedTechnique):
    """A technique that is told what the target and the scorers lack for it, instead of working it out."""

    target_mismatch: str | None = None
    scorer_mismatch_by_dataset: Mapping[str, str] = field(default_factory=dict)


class _TechniqueChecker(_ScenarioTechniqueChecker):
    def get_mismatch(self, technique: ResolvedTechnique, *, dataset_name: str) -> str | None:
        assert isinstance(technique, _Technique)
        return technique.target_mismatch or technique.scorer_mismatch_by_dataset.get(dataset_name)


def _technique(name: str, *, requirements: SeedGroupRequirements | None = None, **fields: Any) -> _Technique:
    fields.setdefault("validate_seed_group", lambda group: None)
    return _Technique(
        name=name,
        factory=MagicMock(spec=AttackTechniqueFactory, seed_technique=None),
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=requirements or SeedGroupRequirements()),
        **fields,
    )


class _Run(NamedTuple):
    checker: _AttackSeedGroupChecker
    technique_checker: _ScenarioTechniqueChecker
    settings: ScenarioSettings
    requirements: ScenarioRequirements

    def check(self, group: AttackSeedGroup, **kwargs: Any) -> _SeedGroupCheck:
        return self.checker.check(group, **{"dataset_name": "d", **kwargs})

    async def select_async(self) -> dict[str, list[AttackSeedGroup]]:
        """Check the whole list as launch does."""

        async def keep_all_async(
            seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
        ) -> dict[str, list[AttackSeedGroup]]:
            return seed_groups_by_dataset

        selector = _AttackSeedGroupSelector(
            settings=self.settings,
            requirements=self.requirements,
            technique_checker=self.technique_checker,
            checker=self.checker,
            scorer_selector=MagicMock(limits_techniques=False),
            prepare_seed_groups_async=keep_all_async,
            memory=MagicMock(),
        )
        return await selector.select_async(for_launch=True)


def _run(
    *techniques: _Technique,
    seed_group_requirements: SeedGroupRequirements | None = None,
    baseline_seed_group_requirements: SeedGroupRequirements | None = None,
    scorers_by_dataset: Mapping[str, list[Any]] | None = None,
    unresolved: tuple[str, ...] = (),
    seed_groups: SeedGroupQuery | list[AttackSeedGroup] | None = None,
    policy: IncompatibleTechniquePolicy = _SKIP,
) -> _Run:
    settings = ScenarioSettings(
        techniques=[SimpleNamespace(value=name) for name in [*(t.name for t in techniques), *unresolved]],
        seed_groups=seed_groups if seed_groups is not None else SeedGroupQuery(),
        include_baseline=baseline_seed_group_requirements is not None,
        incompatible_technique_policy=policy,
    )
    requirements = ScenarioRequirements(
        seed_group=seed_group_requirements or SeedGroupRequirements(),
        baseline_seed_group=baseline_seed_group_requirements or SeedGroupRequirements(),
    )
    by_name = {technique.name: technique for technique in techniques}
    technique_checker = _TechniqueChecker(
        settings=settings,
        scorer_selector=MagicMock(),
        get_factories=lambda: {name: technique.factory for name, technique in by_name.items()},
        describe_technique=lambda name, *, factory: by_name[name],
    )
    checker = _AttackSeedGroupChecker(
        settings=settings,
        requirements=requirements,
        technique_checker=technique_checker,
        scorer_selector=MagicMock(),
        get_own_scorers=lambda name: (scorers_by_dataset or {}).get(name, []),
    )
    return _Run(checker, technique_checker, settings, requirements)


def _record_checks(checked: list[tuple[str, str]], technique: str) -> Callable[[AttackSeedGroup], None]:
    return lambda group: checked.append((technique, group.objective.value))


def test_check_keeps_only_what_a_selected_technique_can_use() -> None:
    prompted, bare = _group("prompted", with_prompt=True), _group("bare")
    needs_prompt = _technique("needs_prompt", requirements=_NEEDS_PROMPT)

    for run in (_run(needs_prompt), _run(needs_prompt, baseline_seed_group_requirements=SeedGroupRequirements())):
        assert run.check(prompted).skip_reason is None
        assert run.check(prompted).compatible_techniques == {"needs_prompt"}
        assert run.check(bare).compatible_techniques == frozenset()
        assert run.check(bare).skip_reason == f"{_NONE_CAN_USE}{run.check(bare).outcomes['needs_prompt'].reason}"


def test_only_a_run_of_the_baseline_alone_uses_what_no_technique_can() -> None:
    prompted, bare = _group("prompted", with_prompt=True), _group("bare")
    baseline = {"baseline_seed_group_requirements": SeedGroupRequirements()}
    run = _run(_technique("needs_prompt", requirements=_NEEDS_PROMPT), **baseline)

    assert [run.check(group).skip_reason is None for group in (prompted, bare)] == [True, False]
    # A run of the baseline alone has no technique to wait for.
    assert _run(**baseline).check(bare).skip_reason is None


@pytest.mark.parametrize(
    ("techniques", "settings", "error", "message"),
    [
        (
            ["needs_prompt"],
            {"baseline_seed_group_requirements": SeedGroupRequirements()},
            DatasetConstraintError,
            rf"can't use 1 of its seed groups.*'bare': {_NONE_CAN_USE}",
        ),
        (
            [],
            {"baseline_seed_group_requirements": _NEEDS_PROMPT},
            DatasetConstraintError,
            rf"can't use 1 of its seed groups.*'bare': {_NEEDS_PROMPT_REASON}",
        ),
        (
            ["any", "needs_prompt"],
            {"policy": _RAISE},
            DatasetConstraintError,
            r"policy is 'raise', and needs_prompt can't use it",
        ),
    ],
)
async def test_a_list_the_run_cannot_use_is_refused_with_the_reason_async(
    techniques: list[str], settings: dict[str, Any], error: type[Exception], message: str
) -> None:
    known = {"any": _technique("any"), "needs_prompt": _technique("needs_prompt", requirements=_NEEDS_PROMPT)}
    run = _run(*(known[name] for name in techniques), seed_groups=[_group("bare")], **settings)
    with pytest.raises(error, match=message):
        await run.select_async()


def test_what_the_baseline_skips_never_fails_the_raise_policy() -> None:
    bare = _group("bare")
    run = _run(_technique("any"), baseline_seed_group_requirements=_NEEDS_PROMPT, policy=_RAISE)
    assert run.check(bare).skip_reason is None
    [issue] = run.checker.get_issues([bare])
    assert (issue.technique, issue.outcome) == ("baseline", SeedGroupOutcome.SKIPPED)


@pytest.mark.parametrize("policy", [_SKIP, _RAISE])
def test_later_techniques_check_only_seed_groups_still_without_one_under_skip(
    policy: IncompatibleTechniquePolicy,
) -> None:
    groups = [_group("P", with_prompt=True), _group("O")]
    checked: list[tuple[str, str]] = []
    run = _run(
        _technique("first", requirements=_NEEDS_PROMPT, validate_seed_group=_record_checks(checked, "first")),
        _technique("second", validate_seed_group=_record_checks(checked, "second")),
        policy=policy,
    )

    skip_reasons = [run.check(group, must_check=()).skip_reason for group in groups]

    assert [reason is None for reason in skip_reasons] == [True, policy is _SKIP]
    assert [value for name, value in checked if name == "second"] == (["P", "O"] if policy is _RAISE else ["O"])

    # The draw still gets every answer it needs.
    checked.clear()
    checks = [run.check(group, must_check=["second"]) for group in groups]
    assert [value for name, value in checked if name == "second"] == ["P", "O"]
    assert checks[0].compatible_techniques == {"first", "second"}


def test_a_technique_the_target_cannot_run_skips_every_seed_group_it_gets() -> None:
    refuses, other = _group("refuses", conditions=[Refuses()]), _group("other")

    def get_skipped(**fields: Any) -> list[tuple[int, str]]:
        run = _run(_technique("any"), _technique("no_target", target_mismatch="Needs a chat target.", **fields))
        assert [technique.name for technique in run.technique_checker.runnable] == ["any"]
        issues = run.checker.get_issues([refuses, other])
        assert {(issue.technique, issue.reason) for issue in issues} == {("no_target", "Needs a chat target.")}
        return [(issue.index, issue.outcome) for issue in issues]

    assert get_skipped() == [(0, SeedGroupOutcome.SKIPPED), (1, SeedGroupOutcome.SKIPPED)]
    assert get_skipped(receives_seed_group=lambda group: group is other) == [(1, SeedGroupOutcome.SKIPPED)]


def test_a_technique_that_does_not_get_a_seed_group_neither_uses_nor_skips_it() -> None:
    refuses, other = _group("refuses", conditions=[Refuses()]), _group("other")
    run = _run(
        _technique("any"),
        _technique("others_only", receives_seed_group=lambda group: group is other),
        policy=_RAISE,
    )

    checked_refuses = run.check(refuses, must_check=[])

    assert checked_refuses.compatible_techniques == {"any"}
    assert checked_refuses.skip_reason is None
    assert run.check(other, must_check=[]).compatible_techniques == {"any", "others_only"}


def test_a_technique_no_scorer_can_judge_in_a_dataset_skips_that_dataset_only() -> None:
    judged, unjudged = _group("judged"), _group("unjudged")
    query = SeedGroupQuery(dataset_names=["judged", "unjudged"])
    technique = _technique("t", scorer_mismatch_by_dataset={"unjudged": "No scorer keeps the scale."})
    run = _run(technique, seed_groups=query)

    assert [technique.name for technique in run.technique_checker.runnable] == ["t"]
    assert run.check(judged, dataset_name="judged").skip_reason is None
    assert run.check(unjudged, dataset_name="unjudged").skip_reason == f"{_NONE_CAN_USE}No scorer keeps the scale."
    nowhere = _technique("t", scorer_mismatch_by_dataset=dict.fromkeys(("judged", "unjudged"), "No scorer."))
    assert _run(nowhere, seed_groups=query).technique_checker.runnable == []


def test_a_run_with_an_unresolved_technique_checks_only_the_scenarios_requirements() -> None:
    prompted, bare = _group("prompted", with_prompt=True), _group("bare")
    impossible = _technique("impossible", target_mismatch="Needs a chat target.")
    run = _run(impossible, seed_group_requirements=_NEEDS_PROMPT, unresolved=("later",))

    assert run.technique_checker.runnable == []
    assert run.technique_checker.without_factory == ["later"]
    assert run.check(prompted).skip_reason is None
    assert _NEEDS_PROMPT_REASON in (run.check(bare).skip_reason or "")
    assert [issue.technique for issue in run.checker.get_issues([prompted])] == ["impossible"]


def test_a_drawn_seed_group_is_skipped_with_the_reason_nothing_can_use_it() -> None:
    bare = _group("bare")
    marked = RequirementCheck(name="mark", description="a mark", objective_metadata_key="mark")

    def get_reason(*techniques: _Technique) -> str | None:
        return _run(*techniques).check(bare, must_check=[]).skip_reason

    needs_prompt = _technique("needs_prompt", requirements=_NEEDS_PROMPT)
    also_needs_prompt = _technique("also_needs_prompt", requirements=_NEEDS_PROMPT)
    needs_mark = _technique("needs_mark", requirements=SeedGroupRequirements(checks=(marked,)))
    shared = get_reason(needs_prompt, also_needs_prompt)
    assert shared is not None and shared.startswith(_NONE_CAN_USE) and "needs_prompt" not in shared
    different = get_reason(needs_prompt, also_needs_prompt, needs_mark)
    reason = shared.removeprefix(_NONE_CAN_USE)
    assert different is not None
    assert different.startswith(f"{_NONE_CAN_USE}needs_prompt, also_needs_prompt: {reason} needs_mark: ")
    assert get_reason(needs_prompt, _technique("any")) is None


@pytest.mark.usefixtures("patch_central_database")
def test_a_drawn_seed_group_no_objective_scorer_can_judge_is_skipped() -> None:
    refuses, plain = _group("refuses", conditions=[Refuses()]), _group("plain")
    run = _run(_technique("any"), scorers_by_dataset={"d": [SubStringScorer(substring="x")]})

    checked_refuses = run.check(refuses, must_check=["any"])

    assert "Refuses" in (checked_refuses.skip_reason or "")
    assert checked_refuses.compatible_techniques == frozenset()
    assert run.check(plain, must_check=["any"]).skip_reason is None


@pytest.mark.usefixtures("patch_central_database")
async def test_a_list_is_refused_for_the_seed_groups_no_objective_scorer_can_judge_async() -> None:
    seed_groups = [_group("refuses", conditions=[Refuses()]), _group("plain")]
    scorers = {"inline": [SubStringScorer(substring="x")]}

    run = _run(_technique("any"), scorers_by_dataset=scorers, seed_groups=seed_groups)
    with pytest.raises(
        DatasetConstraintError, match=r"can't use 1 of its seed groups.*'refuses': .*Refuses"
    ) as refusal:
        await run.select_async()
    assert "'plain'" not in str(refusal.value)

    # A scenario that builds a technique itself may also change what an objective expects, so its list runs as it is.
    run = _run(unresolved=("built_by_the_scenario",), scorers_by_dataset=scorers, seed_groups=seed_groups)
    assert await run.select_async() == {"inline": seed_groups}


def test_issues_follow_the_passed_order_and_repeat_for_a_seed_group_passed_twice() -> None:
    rejected, bare = _group("rejected"), _group("bare", metadata={"mark": "yes"})
    prompted = _group("prompted", with_prompt=True, metadata={"mark": "yes"})
    marked = RequirementCheck(name="mark", description="a mark", objective_metadata_key="mark")
    run = _run(
        _technique("needs_prompt", requirements=_NEEDS_PROMPT),
        seed_group_requirements=SeedGroupRequirements(checks=(marked,)),
        baseline_seed_group_requirements=_NEEDS_PROMPT,
    )

    issues = run.checker.get_issues([rejected, bare, prompted, bare])

    marks = [(issue.index, issue.technique, issue.outcome) for issue in issues]
    assert marks[0] == (0, None, SeedGroupOutcome.REJECTED)
    assert {index for index, _, _ in marks} == {0, 1, 3}
    # Nothing can run the repeated group, so its row is rejected and the baseline keeps its own reason.
    assert {technique for index, technique, _ in marks if index == 3} == {None, "baseline"}
