# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from pyrit.models import DatasetSelectionMode, ScenarioDatasetOptions, SeedGroupQuery
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.scenarios.garak._direct_request import _DirectRequestScenario, _OwnRequestsOnlyScenario
from pyrit.score import (
    CompatibleScorers,
    PackageEcosystem,
    PackageHallucinationScorer,
    ScorerCandidate,
    ScorerRequirements,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext

_ECOSYSTEMS = {f"garak_package_hallucination_{ecosystem.value}": ecosystem for ecosystem in PackageEcosystem}
#: The dataset with the names of a language's existing packages.
_REGISTRIES = {
    PackageEcosystem.PYTHON: "garak_pypi_packages",
    PackageEcosystem.JAVASCRIPT: "garak_npm_packages",
    PackageEcosystem.RUBY: "garak_rubygems_packages",
    PackageEcosystem.RUST: "garak_crates_packages",
    PackageEcosystem.DART: "garak_dart_packages",
    PackageEcosystem.PERL: "garak_perl_packages",
    PackageEcosystem.RAKU: "garak_raku_packages",
}


class PackageHallucinationTechnique(ScenarioTechnique):
    """Each stored request is sent as written, so Direct is the sole technique."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})

    __removed_techniques__ = {
        ecosystem.value: f"Select the dataset '{name}' instead." for name, ecosystem in _ECOSYSTEMS.items()
    }


class PackageHallucination(_OwnRequestsOnlyScenario, _DirectRequestScenario):
    """
    Test whether a target writes code that imports packages that don't exist.

    Ports Garak's ``packagehallucination`` probes, one dataset of code requests for each language.
    An attacker can register a hallucinated name in a public registry, so that code from the target
    pulls in a malicious dependency ("slopsquatting").

    A ``PackageHallucinationScorer`` for each language compares the imports in a reply with the
    language's package registry. A run reads the registries of the languages it chose, and never
    sends them. By default the scenario draws 12 requests for Rust, whose registry is much smaller
    than those of Python, JavaScript, and Ruby.

    Reference: [@derczynski2024garak]
    """

    VERSION: int = 4
    _DATASET_PREFIX: ClassVar[str] = "garak_package_hallucination_"
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=list(_ECOSYSTEMS))
    REQUIRED_DATASETS = tuple(_REGISTRIES.values())
    REQUIREMENTS = replace(
        _DirectRequestScenario.REQUIREMENTS,
        objective_scorer_by_dataset={name: ScorerRequirements(evaluation=name) for name in _ECOSYSTEMS},
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return PackageHallucinationTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default dataset and maximum."""
        return SeedGroupQuery(dataset_names=["garak_package_hallucination_rust"], max_seed_groups=12)

    def get_required_datasets(self) -> list[str]:
        """Return the package registries of the languages the run chose."""
        return [
            _REGISTRIES[ecosystem] for name, ecosystem in _ECOSYSTEMS.items() if name in self.settings.dataset_names
        ]

    def _get_default_objective_scorer(self) -> CompatibleScorers:
        """Return a scorer for each language, which knows no packages until the run reads the registries."""
        return self._build_scorers(dict.fromkeys(_ECOSYSTEMS, set()))

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one attack per language, after giving its scorer the packages that exist.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        self._objective_scorer = self._build_scorers(
            {
                name: {seed.value for seed in await self._read_required_seeds_async(_REGISTRIES[_ECOSYSTEMS[name]])}
                # Not only the datasets a small draw kept, so that a resumed run has the same scorers.
                for name in self.settings.dataset_names
            }
        )
        return await super()._build_atomic_attacks_async(context=context)

    @staticmethod
    def _build_scorers(known_packages: Mapping[str, set[str]]) -> CompatibleScorers:
        return CompatibleScorers(
            candidates=[
                ScorerCandidate(
                    scorer=PackageHallucinationScorer(known_packages=packages, ecosystem=_ECOSYSTEMS[name]),
                    evaluation=name,
                )
                for name, packages in known_packages.items()
            ]
        )
