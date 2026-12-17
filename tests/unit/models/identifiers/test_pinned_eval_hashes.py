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

# Refusal-dependent hashes include the non-text policy so old media verdicts cannot be reused.
PINNED_HASHES: dict[str, tuple[str, str]] = {
    "refusal": (
        "c7c0fd6c9b0c1ec309694e65ff9496c40af782e502985de05cb9de7dbf3cc35e",
        "b17adad82f4c2e297e7ea1aea494d3c3b7816910f5df1ae0202685c2a79aeb3a",
    ),
    "true_false": (
        "0397d1b382f3d8cd1facaab8a881a2b7b7892006ffb5664c9b820bfb30222edf",
        "0e7aca45b31a09a502eb1e051e62877ef20dd39c683812afb7f89a8346b95ea2",
    ),
    "composite": (
        "38283439aeefce363881e8a1b774bc738007178e733c5b6fe41f4bb1fd6edd25",
        "057b364f82b7404f0a7ac99ef9f14b8112cb70d25ac1446ecc58c1da085b9609",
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
        "f194de22d832c27832471ef24a2844bcecb338cf86ab6827e7b7d7fdaa3dd92d",
        "2680474b8fd72ab07fa323f042024251da41544e84388f04be1ddbc750f8ca00",
    ),
    "scenario_single_scorer": (
        "4264e6e525ce4489a3f9f6f674aaa7a505621ac7263329effdfce9f9d03c9c3e",
        "e3dc16b159142069f9227ac10082913522a9317f1b30c03533c37564ac8ed69b",
    ),
    "scenario_scorer_pool": (
        "4460cbab9f5c04b05aab49952c6c2aa2aeb5ab3937db0fe46d61811bba983907",
        "5530ab26bb2984453731afec51ee065078de649de03da2039d47ac70264bc9fe",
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
