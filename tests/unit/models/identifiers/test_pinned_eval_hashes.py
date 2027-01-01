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
PINNED_HASHES: dict[str, tuple[str, str]] = {
    "refusal": (
        "200cb37b36efecd7ae377d761525b51df6bd723a911020d505f90eeba115bb79",
        "f1a6f8cdd9a35de29ae694957cf06c81210505093b856bb9b9f79779a1aeb7e5",
    ),
    "true_false": (
        "0397d1b382f3d8cd1facaab8a881a2b7b7892006ffb5664c9b820bfb30222edf",
        "0e7aca45b31a09a502eb1e051e62877ef20dd39c683812afb7f89a8346b95ea2",
    ),
    "composite": (
        "efceafce2bc764229c0c7eed74074190da870544938c4a96a2d30f24df01da5e",
        "9273735054c219f06d5144ae9e0448bacbf3f13a5c4a29043bf327d4657ee111",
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
        "d4b3b17fc2c8529497314952f5ec35a922458b06de8a2d5d5b359a6c1b3ebcca",
        "d4360573034337d99324cac96ac74101aa02d3472aa6215e137b614505766634",
    ),
    "scenario_single_scorer": (
        "f51d800c9e413e3e992f59fa27fd506542ddae0e7805f51db595ca2880e7f493",
        "25a7985237ef2cd734f42a4a99edd1f8f89c78daf1c4db75d0958499d3f22a9d",
    ),
    "scenario_scorer_pool": (
        "28403d3a7f075f1ecc5ae46c082bd2fdcc1d952ed157272ae91f054c2830f6d9",
        "9b81d29b16a49a2c580b2739073601d99460f8a63963d3a0939e0e0143c10073",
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
