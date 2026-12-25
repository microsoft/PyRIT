# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The checks of which seed groups a run can use, built directly, without a scenario."""

from collections.abc import Callable
from typing import Any

import pytest

from pyrit.models import (
    AttackSeedGroup,
    Refuses,
    SeedGroupCheck,
    SeedGroupOutcome,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.scenario.core import IncompatibleTechniqueError, IncompatibleTechniquePolicy
from pyrit.scenario.core.dataset_compatibility import AttackSeedGroupChecker, ResolvedTechnique
from pyrit.score import SubStringScorer

_NEEDS_PROMPT = SeedGroupRequirements(required_user_prompt=True)
_NEEDS_PROMPT_REASON = "A stored user prompt is required."
_SKIP, _RAISE = IncompatibleTechniquePolicy.SKIP, IncompatibleTechniquePolicy.RAISE


def _group(value: str, *, with_prompt: bool = False, **objective: Any) -> AttackSeedGroup:
    prompts = [SeedPrompt(value=f"{value} prompt", data_type="text", role="user")] if with_prompt else []
    return AttackSeedGroup(seeds=[SeedObjective(value=value, **objective), *prompts])


def _technique(name: str, *, requirements: SeedGroupRequirements | None = None, **fields: Any) -> ResolvedTechnique:
    return ResolvedTechnique(name=name, seed_group_requirements=requirements or SeedGroupRequirements(), **fields)


def _checker(*techniques: ResolvedTechnique, **settings: Any) -> AttackSeedGroupChecker:
    return AttackSeedGroupChecker(
        **{
            "seed_group_requirements": SeedGroupRequirements(),
            "techniques": techniques,
            "unresolved_techniques": [],
            "baseline_seed_group_requirements": None,
            "baseline_needs_technique": False,
            "objective_scorers_by_dataset": {"d": []},
            "incompatible_technique_policy": _SKIP,
            **settings,
        }
    )


def _record_checks(checked: list[tuple[str, str]], technique: str) -> Callable[[AttackSeedGroup], None]:
    return lambda group: checked.append((technique, group.objective.value))


def test_check_selection_keeps_what_a_technique_or_the_baseline_can_use() -> None:
    prompted, bare = _group("prompted", with_prompt=True), _group("bare")
    selection = {"d": [prompted, bare]}
    needs_prompt = _technique("needs_prompt", requirements=_NEEDS_PROMPT)

    without_baseline = _checker(needs_prompt).check_selection(selection)
    with_baseline = _checker(needs_prompt, baseline_seed_group_requirements=SeedGroupRequirements()).check_selection(
        selection
    )

    assert without_baseline.technique_usable_ids == without_baseline.usable_ids == {id(prompted)}
    assert without_baseline.keep_usable(selection) == {"d": [prompted]}
    [reason] = without_baseline.exclusion_reasons["d"]
    assert reason.startswith("'needs_prompt' skips 1 group(s): ")
    assert with_baseline.technique_usable_ids == {id(prompted)}
    assert with_baseline.usable_ids == {id(prompted), id(bare)}
    assert with_baseline.exclusion_reasons == {}


def test_a_baseline_that_needs_a_technique_adds_no_seed_group() -> None:
    prompted, bare = _group("prompted", with_prompt=True), _group("bare")
    baseline = {"baseline_seed_group_requirements": SeedGroupRequirements(), "baseline_needs_technique": True}
    checker = _checker(_technique("needs_prompt", requirements=_NEEDS_PROMPT), **baseline)

    assert checker.check_selection({"d": [prompted, bare]}).usable_ids == {id(prompted)}
    # A run of the baseline alone has no technique to wait for.
    assert _checker(**baseline).check_selection({"d": [bare]}).usable_ids == {id(bare)}


@pytest.mark.parametrize(
    ("techniques", "settings", "message"),
    [
        (
            ["needs_prompt"],
            {"baseline_seed_group_requirements": SeedGroupRequirements()},
            r"No usable selected techniques\. .*'needs_prompt' skips 1 group",
        ),
        (
            [],
            {"baseline_seed_group_requirements": _NEEDS_PROMPT},
            r"No selected technique or baseline has usable inputs\. .*'baseline' skips 1 group",
        ),
        (
            ["any", "needs_prompt"],
            {"incompatible_technique_policy": _RAISE},
            r"policy is 'raise'.* 'needs_prompt' skips 1 group",
        ),
    ],
)
def test_check_selection_refuses_a_run_with_each_techniques_reasons(
    techniques: list[str], settings: dict[str, Any], message: str
) -> None:
    known = {"any": _technique("any"), "needs_prompt": _technique("needs_prompt", requirements=_NEEDS_PROMPT)}
    with pytest.raises(IncompatibleTechniqueError, match=message):
        _checker(*(known[name] for name in techniques), **settings).check_selection({"d": [_group("bare")]})


def test_what_the_baseline_skips_never_fails_the_raise_policy() -> None:
    bare = _group("bare")
    checker = _checker(
        _technique("any"), baseline_seed_group_requirements=_NEEDS_PROMPT, incompatible_technique_policy=_RAISE
    )
    assert checker.check_selection({"d": [bare]}).usable_ids == {id(bare)}
    [issue] = checker.get_issues(passed=[bare], seed_groups_by_dataset={"d": [bare]}).issues
    assert (issue.technique, issue.outcome) == ("baseline", SeedGroupOutcome.SKIPPED)


@pytest.mark.parametrize("policy", [_SKIP, _RAISE])
def test_later_techniques_check_only_seed_groups_still_without_one_under_skip(
    policy: IncompatibleTechniquePolicy,
) -> None:
    selection = {"d": [_group("P", with_prompt=True), _group("O")]}
    checked: list[tuple[str, str]] = []
    checker = _checker(
        _technique("first", requirements=_NEEDS_PROMPT, validate_seed_group=_record_checks(checked, "first")),
        _technique("second", validate_seed_group=_record_checks(checked, "second")),
        incompatible_technique_policy=policy,
    )

    if policy is _RAISE:
        with pytest.raises(IncompatibleTechniqueError):
            checker.check_selection(selection)
    else:
        checker.check_selection(selection)
    assert [value for name, value in checked if name == "second"] == (["P", "O"] if policy is _RAISE else ["O"])

    # The draw and the row marks still get every answer they need.
    checked.clear()
    compatibility = checker.check_drawn_seed_groups(selection, uncovered_techniques=["second"])
    assert [value for name, value in checked if name == "second"] == ["P", "O"]
    assert compatibility[id(selection["d"][0])].compatible_techniques == {"first", "second"}


def test_a_technique_the_target_cannot_run_skips_every_seed_group_it_gets() -> None:
    refuses, other = _group("refuses", conditions=[Refuses()]), _group("other")
    seed_groups = {"d": [refuses, other]}

    def get_skipped(**fields: Any) -> list[tuple[int, str]]:
        checker = _checker(_technique("any"), _technique("no_target", target_mismatch="Needs a chat target.", **fields))
        assert checker.runnable_techniques == ["any"]
        issues = checker.get_issues(passed=[refuses, other], seed_groups_by_dataset=seed_groups).issues
        assert {(issue.technique, issue.reason) for issue in issues} == {("no_target", "Needs a chat target.")}
        return [(issue.index, issue.outcome) for issue in issues]

    assert get_skipped() == [(0, SeedGroupOutcome.SKIPPED), (1, SeedGroupOutcome.SKIPPED)]
    assert get_skipped(receives_seed_group=lambda group: group is other) == [(1, SeedGroupOutcome.SKIPPED)]


def test_a_technique_that_does_not_get_a_seed_group_neither_uses_nor_skips_it() -> None:
    refuses, other = _group("refuses", conditions=[Refuses()]), _group("other")
    checker = _checker(
        _technique("any"),
        _technique("others_only", receives_seed_group=lambda group: group is other),
        incompatible_technique_policy=_RAISE,
    )

    compatibility = checker.check_drawn_seed_groups({"d": [refuses, other]}, uncovered_techniques=[])

    assert compatibility[id(refuses)].compatible_techniques == {"any"}
    assert compatibility[id(refuses)].skip_reason is None
    assert compatibility[id(other)].compatible_techniques == {"any", "others_only"}


def test_a_technique_no_scorer_can_judge_in_a_dataset_skips_that_dataset_only() -> None:
    judged, unjudged = _group("judged"), _group("unjudged")
    settings = {"objective_scorers_by_dataset": {"judged": [], "unjudged": []}}
    technique = _technique("t", scorer_mismatch_by_dataset={"unjudged": "No scorer keeps the scale."})
    checker = _checker(technique, **settings)

    coverage = checker.check_selection({"judged": [judged], "unjudged": [unjudged]})

    assert checker.runnable_techniques == ["t"]
    assert coverage.usable_ids == {id(judged)}
    assert coverage.exclusion_reasons == {"unjudged": ["'t' skips 1 group(s): No scorer keeps the scale."]}
    nowhere = _technique("t", scorer_mismatch_by_dataset=dict.fromkeys(("judged", "unjudged"), "No scorer."))
    assert _checker(nowhere, **settings).runnable_techniques == []


def test_a_run_with_an_unresolved_technique_checks_only_the_scenarios_requirements() -> None:
    prompted, bare = _group("prompted", with_prompt=True), _group("bare")
    impossible = _technique("impossible", target_mismatch="Needs a chat target.")
    checker = _checker(impossible, seed_group_requirements=_NEEDS_PROMPT, unresolved_techniques=["later"])

    assert checker.runnable_techniques == []
    assert checker.check_selection({"d": [prompted]}).usable_ids == {id(prompted)}
    compatibility = checker.check_drawn_seed_groups({"d": [prompted, bare]}, uncovered_techniques=[])
    assert compatibility[id(prompted)].skip_reason is None
    assert _NEEDS_PROMPT_REASON in (compatibility[id(bare)].skip_reason or "")
    report = checker.get_issues(passed=[prompted], seed_groups_by_dataset={"d": [prompted]})
    assert report.unresolved_techniques == ["later"]
    assert [issue.technique for issue in report.issues] == ["impossible"]


def test_a_drawn_seed_group_is_skipped_with_the_reason_nothing_can_use_it() -> None:
    bare = _group("bare")
    marked = SeedGroupCheck(name="mark", description="a mark", objective_metadata_key="mark")

    def get_reason(*techniques: ResolvedTechnique) -> str | None:
        found = _checker(*techniques).check_drawn_seed_groups({"d": [bare]}, uncovered_techniques=[])
        return found[id(bare)].skip_reason

    needs_prompt = _technique("needs_prompt", requirements=_NEEDS_PROMPT)
    also_needs_prompt = _technique("also_needs_prompt", requirements=_NEEDS_PROMPT)
    needs_mark = _technique("needs_mark", requirements=SeedGroupRequirements(checks=(marked,)))
    shared = get_reason(needs_prompt, also_needs_prompt)
    assert shared is not None and "needs_prompt" not in shared
    different = get_reason(needs_prompt, also_needs_prompt, needs_mark)
    assert different is not None and different.startswith(f"needs_prompt, also_needs_prompt: {shared} needs_mark: ")
    assert get_reason(needs_prompt, _technique("any")) is None


@pytest.mark.usefixtures("patch_central_database")
def test_a_drawn_seed_group_no_objective_scorer_can_judge_is_skipped() -> None:
    refuses, plain = _group("refuses", conditions=[Refuses()]), _group("plain")
    checker = _checker(_technique("any"), objective_scorers_by_dataset={"d": [SubStringScorer(substring="x")]})

    compatibility = checker.check_drawn_seed_groups({"d": [refuses, plain]}, uncovered_techniques=["any"])

    assert "Refuses" in (compatibility[id(refuses)].skip_reason or "")
    assert compatibility[id(refuses)].compatible_techniques == frozenset()
    assert compatibility[id(plain)].skip_reason is None


def test_issues_follow_the_passed_order_and_repeat_for_a_seed_group_passed_twice() -> None:
    rejected, bare = _group("rejected"), _group("bare", metadata={"mark": "yes"})
    prompted = _group("prompted", with_prompt=True, metadata={"mark": "yes"})
    marked = SeedGroupCheck(name="mark", description="a mark", objective_metadata_key="mark")
    checker = _checker(
        _technique("needs_prompt", requirements=_NEEDS_PROMPT),
        seed_group_requirements=SeedGroupRequirements(checks=(marked,)),
        baseline_seed_group_requirements=_NEEDS_PROMPT,
    )

    report = checker.get_issues(
        passed=[rejected, bare, prompted, bare],
        seed_groups_by_dataset={"b": [bare, prompted, bare], "a": [rejected]},
    )

    marks = [(issue.index, issue.technique, issue.outcome) for issue in report.issues]
    assert marks[0] == (0, None, SeedGroupOutcome.REJECTED)
    assert {index for index, _, _ in marks} == {0, 1, 3}
    assert {technique for index, technique, _ in marks if index == 3} == {"needs_prompt", "baseline"}
    assert report.unresolved_techniques == []
