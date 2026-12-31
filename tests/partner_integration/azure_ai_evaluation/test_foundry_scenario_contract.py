# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Contract tests for Foundry scenario APIs used by azure-ai-evaluation.

The azure-ai-evaluation red team module uses the scenario framework for attack execution:
- FoundryExecutionManager creates RedTeamAgent instances per risk category
- StrategyMapper maps AttackStrategy enum → FoundryTechnique
- RAI objectives have to reach RedTeamAgent as a list of AttackSeedGroup in seed_groups. DatasetConfiguration,
  which DatasetConfigurationBuilder produced, is gone.
- ScenarioOrchestrator processes ScenarioResult and AttackResult
- RAIServiceScorer uses AttackScoringConfig for scoring configuration
"""

from pyrit.executor.attack import AttackScoringConfig
from pyrit.scenario import ScenarioTechnique
from pyrit.scenario.foundry import FoundryTechnique, RedTeamAgent  # type: ignore[ty:import-not-found]


class TestRedTeamStrategyContract:
    """Validate FoundryTechnique availability and structure."""

    def test_foundry_strategy_is_scenario_technique(self):
        """FoundryTechnique should extend ScenarioTechnique."""
        assert issubclass(FoundryTechnique, ScenarioTechnique)


class TestRedTeamScenarioContract:
    """Validate RedTeamAgent importability."""

    def test_red_team_agent_importable(self):
        """ScenarioOrchestrator creates RedTeamAgent instances."""
        assert RedTeamAgent is not None


class TestSeedGroupsContract:
    """Validate how RAI objectives reach a run."""

    def test_red_team_agent_takes_a_list_of_seed_groups(self):
        """A list of AttackSeedGroup in ``seed_groups`` replaces the DatasetConfiguration that the SDK built."""
        assert "seed_groups" in {parameter.name for parameter in RedTeamAgent.supported_parameters()}


class TestAttackScoringConfigContract:
    """Validate AttackScoringConfig availability."""

    def test_attack_scoring_config_has_expected_fields(self):
        """AttackScoringConfig should accept objective_scorer and refusal_scorer."""
        config = AttackScoringConfig()
        assert hasattr(config, "objective_scorer")
        assert hasattr(config, "refusal_scorer")


class TestScenarioResultContract:
    """Validate ScenarioResult and AttackResult importability."""

    def test_scenario_result_importable(self):
        """ScenarioOrchestrator reads ScenarioResult."""
        from pyrit.models import ScenarioResult

        assert ScenarioResult is not None

    def test_attack_result_importable(self):
        """FoundryResultProcessor processes AttackResult."""
        from pyrit.models import AttackResult

        assert AttackResult is not None

    def test_attack_outcome_importable(self):
        """FoundryResultProcessor checks AttackOutcome values."""
        from pyrit.models import AttackOutcome

        assert AttackOutcome is not None
