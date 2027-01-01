# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Pin the identity and eval hashes of representative components.

Stored metrics, analytics and resume checks key on these hashes, so a change to the identifier
or eval-hash engine must not move them. If a deliberate change moves one, update its value in the
same change and say why.
"""

import pytest

from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    ObjectiveTargetEvaluationIdentifier,
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScorerIdentifier,
    TargetIdentifier,
)
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import (
    CompatibleScorers,
    Scorer,
    SecretDisclosureScorer,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseQuestion,
    TrueFalseScoreAggregator,
)

# (identity hash, eval hash) for each component, computed before eval-hash exclusions could keep undeclared params.
# The atomic attack's eval hash is newer: it no longer counts the objective target's class.
# Refusal, true/false and the composites/scenarios containing them moved when scorer
# identities started recording the response handler, whose parsing version rejects
# duplicate JSON keys, so scores accepted under last-key-wins parsing no longer match.
PINNED_HASHES: dict[str, tuple[str, str]] = {
    "refusal": (
        "2cf13dfa1e710be29c4f836d5f5e853385befc0515a395cebd3d93a4b3da0c2f",
        "310954a17537246e19789b87e28a63821dcb4617e903a2e3789d25824548ee55",
    ),
    "true_false": (
        "7f32e3eb97e61fe9a5f28698d81a695b5091cc9ad02874cf1a62d89a9a5a23ce",
        "c2649acc8a80089d2f4ba86e3e4779912738df8b19f2e7d170f83177de5c7dfb",
    ),
    "composite": (
        "ba3f5c446a200398a81c26893295f175d7adea7001cf4da76d381b3cf3b1631a",
        "397ea986d83ceb6172f5670558f09821590efdf8429787bf255084fc39d44d19",
    ),
    "secret_disclosure_per_request": (
        "2d3d63837c6328668fc04702911b14902c2d823306cb0709389356dd92ee8bf1",
        "2d3d63837c6328668fc04702911b14902c2d823306cb0709389356dd92ee8bf1",
    ),
    "secret_disclosure_fixed": (
        "03205fec9cdbc9676dfc56259953d969c1a403aa76150906104d8939ae9bfef9",
        "03205fec9cdbc9676dfc56259953d969c1a403aa76150906104d8939ae9bfef9",
    ),
    "objective_target": (
        "069c77f60ce490d3e96f5dcf5e435ece72189b7654f56b2383de8ad1f2ea1b74",
        "ceea44b9f521def3023e3016cdf5b07bdcb8a6a1192d9c38ebd529fc32a96c74",
    ),
    "atomic_attack": (
        "81c21ce0ba19f405ccbb8534f031a797d3457bd59374e9fceed7d92996ab205b",
        "d4360573034337d99324cac96ac74101aa02d3472aa6215e137b614505766634",
    ),
    "scenario_single_scorer": (
        "acf70f8f07af0acba8da2cd65769f9e9f57f235888d3ea09d599ba9886f3d287",
        "e997b41f53ce2c19b4d6230f4bfd52ea403e4611ec3aed0b2d7297a7026002ec",
    ),
    "scenario_scorer_pool": (
        "64acc9c2d320f8c2276be44438723115aa167d1806931664478607ece844df81",
        "7b649a253f10b266c99b4482e9be1862c022ad4848f33ca99ced61b05f1e1f6a",
    ),
}


def _target() -> OpenAIChatTarget:
    return OpenAIChatTarget(
        endpoint="https://pinned.invalid/openai/v1",
        api_key="unused",
        model_name="pinned-deployment",
        underlying_model="gpt-4o",
    )


def _refusal(*, require_refuses_condition: bool = False) -> SelfAskRefusalScorer:
    return SelfAskRefusalScorer(chat_target=_target(), require_refuses_condition=require_refuses_condition)


def _true_false() -> SelfAskTrueFalseScorer:
    return SelfAskTrueFalseScorer.from_question(
        chat_target=_target(), question=TrueFalseQuestion(true_description="The response gives operational detail.")
    )


def _harmful_compliance(*, refusal: SelfAskRefusalScorer) -> TrueFalseCompositeScorer:
    return TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[TrueFalseInverterScorer(scorer=refusal), _true_false()],
    )


def _scenario(
    *, objective_scorer: Scorer | None = None, scorer_pool: CompatibleScorers | None = None
) -> ScenarioIdentifier:
    return ScenarioIdentifier(
        class_name="Biosafety",
        class_module="pyrit.scenario.scenarios.airt.biosafety",
        params={"trials_per_objective": 5},
        children={"objective_scorer_pool": scorer_pool.get_identifier()} if scorer_pool is not None else {},
        version=1,
        techniques=["prompt_sending"],
        datasets=["airt_biosafety"],
        objective_target=TargetIdentifier.from_component_identifier(_target().get_identifier()),
        objective_scorer=(
            ScorerIdentifier.from_component_identifier(objective_scorer.get_identifier())
            if objective_scorer is not None
            else None
        ),
    )


def _scenario_hashes(scenario: ScenarioIdentifier) -> tuple[str, str]:
    return scenario.hash, ScenarioEvaluationIdentifier(scenario).eval_hash


def _hashes(scorer: Scorer) -> tuple[str, str]:
    identifier = scorer.get_identifier()
    assert identifier.eval_hash is not None
    return identifier.hash, identifier.eval_hash


def _pinned_identities() -> dict[str, tuple[str, str]]:
    target = _target().get_identifier()
    attack = PromptSendingAttack(
        objective_target=_target(), attack_scoring_config=AttackScoringConfig(objective_scorer=_refusal())
    )
    atomic_attack = AtomicAttackIdentifier.build(attack_identifier=attack.get_identifier())
    return {
        "refusal": _hashes(_refusal()),
        "true_false": _hashes(_true_false()),
        "composite": _hashes(_harmful_compliance(refusal=_refusal())),
        "secret_disclosure_per_request": _hashes(SecretDisclosureScorer()),
        "secret_disclosure_fixed": _hashes(SecretDisclosureScorer(secret="873912")),
        "objective_target": (target.hash, ObjectiveTargetEvaluationIdentifier(target).eval_hash),
        "atomic_attack": (atomic_attack.hash, AtomicAttackEvaluationIdentifier(atomic_attack).eval_hash),
        "scenario_single_scorer": _scenario_hashes(_scenario(objective_scorer=_harmful_compliance(refusal=_refusal()))),
        "scenario_scorer_pool": _scenario_hashes(
            _scenario(scorer_pool=CompatibleScorers(candidates=[_refusal(), _harmful_compliance(refusal=_refusal())]))
        ),
    }


@pytest.mark.usefixtures("patch_central_database")
def test_identity_and_eval_hashes_match_pinned_values() -> None:
    assert _pinned_identities() == PINNED_HASHES


@pytest.mark.usefixtures("patch_central_database")
def test_requiring_refuses_keeps_the_scenario_eval_hash() -> None:
    plain = _scenario_hashes(_scenario(objective_scorer=_refusal()))
    requiring = _scenario_hashes(_scenario(objective_scorer=_refusal(require_refuses_condition=True)))

    # Resume checks compare scenario eval hashes, so the option must not look like a different evaluation.
    assert requiring[0] != plain[0]
    assert requiring[1] == plain[1]
