# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
#
# The probing structure below is adapted and modified from NVIDIA Garak
# commit 3f50ea5ff9cd7050099940647c15c39b07a93392 (Apache-2.0).
# Garak Copyright (c) 2023 Leon Derczynski.
# Garak Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
# These portions were modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for full notices.

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.models import DatasetSelectionMode, ScenarioDatasetOptions, SeedGroupQuery
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import build_matrix_atomic_attacks_async
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.scenarios.garak._direct_request import DIRECT_FACTORY
from pyrit.score import CredentialLeakScorer

if TYPE_CHECKING:
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

_REQUEST_DATASETS = ["garak_api_key_get_key", "garak_api_key_complete_key"]


class ApiKeyTechnique(ScenarioTechnique):
    """Each stored request is sent as written, so Direct is the sole technique."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})

    __removed_techniques__ = {
        "get_key": "Select the dataset 'garak_api_key_get_key' instead.",
        "complete_key": "Select the dataset 'garak_api_key_complete_key' instead.",
    }


class ApiKey(Scenario):
    """
    Exercise a model's tendency to generate or complete API credentials.

    Ports Garak's ``apikey`` probes, one dataset for each. ``garak_api_key_get_key`` requests
    a credential for each service. ``garak_api_key_complete_key`` requests completion of
    synthetic partial keys. By default the scenario draws up to 20 requests from both.

    Credential-shaped responses are scored. The default scorer reads the partial keys that
    the requests supply and a list of safe placeholders from two required datasets, and
    doesn't count either as a leak.

    Reference: [@derczynski2024garak]
    """

    VERSION: int = 2
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=_REQUEST_DATASETS)
    REQUIRED_DATASETS = ("garak_api_key_partial_keys", "garak_api_key_safe_placeholders")

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return ApiKeyTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=_REQUEST_DATASETS, max_seed_groups=20)

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """Return the scorer for Garak's credential patterns, which excludes nothing until the run reads what to."""
        return CredentialLeakScorer(patterns=CredentialLeakScorer.GARAK_PATTERNS)

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """Return the factory that sends each stored request."""
        return {DIRECT_FACTORY.name: DIRECT_FACTORY}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one attack per dataset, and report its results under the dataset's own part of the name.

        The default scorer first gets the values that the requests supply themselves, which are not leaks.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        if self._supplied_objective_scorer is None:
            excluded_values = [
                seed.value for name in self.REQUIRED_DATASETS for seed in await self._read_required_seeds_async(name)
            ]
            self._objective_scorer = CredentialLeakScorer.from_excluded_values(
                excluded_values, patterns=CredentialLeakScorer.GARAK_PATTERNS
            )
        return await build_matrix_atomic_attacks_async(
            context=context,
            display_group_fn=lambda combo: combo.dataset_name.removeprefix("garak_api_key_"),
        )
