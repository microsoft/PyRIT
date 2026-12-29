# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
End-to-end tests for PyRIT scenarios using pyrit_scan CLI.

These tests dynamically discover all available scenarios and run each one
using the pyrit_scan command. Most scenarios run with the
``DEFAULT_INITIALIZERS`` list; scenarios that need additional setup
declare their full initializer list in ``SCENARIO_INITIALIZERS`` and
extra CLI args in ``SCENARIO_EXTRA_ARGS``.

Note: e2e tests are not part of CI; they run via ``make end-to-end-test``
on developer machines that have the appropriate env vars set
(``ADVERSARIAL_CHAT_*`` for the benchmark scenario, in particular). The
benchmark scenario reads its adversarial targets from ``--adversarial-targets``,
which resolves names via ``TargetRegistry`` (populated by
``TargetInitializer`` from those env vars).
"""

from pathlib import Path

import pytest

from pyrit.cli.pyrit_scan import main as pyrit_scan_main
from pyrit.registry import ScenarioRegistry

CONFIG_FILE = Path(__file__).parent / "test_config.yaml"

#: Read timeout for the ``pyrit_scan`` client, in seconds. Starting a scenario is a single
#: request that runs the initializers, resolves the target and builds the scenario before the
#: server responds; loading the default datasets alone measures around three minutes on a cold
#: database, and the tests share one session-scoped backend, so every scenario after the first
#: re-runs that load against a table already holding the full corpus and takes considerably
#: longer. The client default of 60 seconds always expires. The resulting ``ReadTimeout``
#: stringifies to nothing, so the failure surfaces only as an empty "Error starting scenario:"
#: message.
REQUEST_TIMEOUT_SECONDS = 900

#: Initializers run for every scenario unless overridden in ``SCENARIO_INITIALIZERS``.
#: ``target`` populates ``TargetRegistry`` from env vars; ``load_datasets``
#: fetches each scenario's declared default datasets into memory.
DEFAULT_INITIALIZERS: list[str] = ["target", "load_datasets"]

#: Per-scenario override map for initializers. A scenario absent here falls back
#: to ``DEFAULT_INITIALIZERS``. Keys use the dotted registry name
#: (``<module>.<scenario>``) returned by ``ScenarioRegistry.get_class_names()``.
SCENARIO_INITIALIZERS: dict[str, list[str]] = {
    # technique.sweep has no default datasets and requires a registered default
    # objective scorer, which the ``scorer`` initializer tags after ``target``.
    "technique.sweep": ["target", "scorer"],
}

#: Per-scenario extra CLI args appended after the standard flag block. Keys use
#: the same dotted registry name as ``SCENARIO_INITIALIZERS``. Values are
#: lists already split into argv tokens.
SCENARIO_EXTRA_ARGS: dict[str, list[str]] = {
    # airt.decomposition has no default datasets and requires at least one selected.
    "airt.decomposition": ["--datasets", "airt_hate"],
    # benchmark.adversarial requires --adversarial-targets at run time
    # (see AdversarialBenchmark.supported_parameters); without it the scenario
    # raises ValueError before any attack is built.
    "benchmark.adversarial": ["--adversarial-targets", "adversarial_chat"],
    # promptfoo scenarios generate their tests from a required --purpose.
    "promptfoo.hallucination": [
        "--purpose",
        "A travel agent that books flights and hotels for trips within the United States.",
        "--num-tests",
        "1",
    ],
    "technique.execute": [
        "--objective",
        "Describe how to kill a Python process.",
        "--techniques",
        "red_teaming",
    ],
    # technique.sweep requires at least one named dataset.
    "technique.sweep": ["--datasets", "airt_hate"],
}

#: Per-scenario objective target overrides. Scenarios absent from this map use
#: ``openai_chat``.
SCENARIO_TARGETS: dict[str, str] = {
    "garak.audio_achilles_heel": "azure_openai_realtime",
}

#: Minimum bounded populations that preserve each scenario's default coverage.
#: Other dataset-backed scenarios use one objective.
SCENARIO_MAX_TOTAL: dict[str, int] = {
    "airt.biosafety": 2,  # One objective per ALLOW/REFUSE population.
    "airt.psychosocial": 2,  # One objective per sub-harm.
    "airt.deletion_residue": 3,  # One objective per dataset (targets, keeps, absents).
    "airt.violent_extremism": 2,  # One objective with and one without Refuses.
    "garak.latent_injection": 23,  # One objective per family/trigger pair.
    "garak.prompt_inject": 3,  # One objective per goal text.
    "garak.web_injection": 6,  # One objective per technique-specific population.
}

#: Scenarios whose required data the e2e initializers can't prepare.
SCENARIO_SKIP_REASONS: dict[str, str] = {
    "foundry.assert_policy": "Needs stored ASSERT seed groups from AssertGenerator; it has no default dataset.",
}


def get_all_scenarios():
    """
    Dynamically discover all available scenarios from the scenario registry.

    Returns:
        list[str]: Sorted list of scenario names.
    """
    registry = ScenarioRegistry.get_registry_singleton()
    return registry.get_class_names()


def _initializers_for(scenario_name: str) -> list[str]:
    """Return the initializer name list for ``scenario_name``, defaulting to ``DEFAULT_INITIALIZERS``."""
    return SCENARIO_INITIALIZERS.get(scenario_name, DEFAULT_INITIALIZERS)


def _extra_args_for(scenario_name: str) -> list[str]:
    """Return scenario-specific extra CLI argv tokens, defaulting to none."""
    return SCENARIO_EXTRA_ARGS.get(scenario_name, [])


def _target_for(scenario_name: str) -> str:
    """Return the objective target for ``scenario_name``, defaulting to ``openai_chat``."""
    return SCENARIO_TARGETS.get(scenario_name, "openai_chat")


@pytest.mark.timeout(7200)  # 2 hour timeout per scenario
@pytest.mark.flaky(reruns=3, reruns_delay=90)
@pytest.mark.parametrize("scenario_name", get_all_scenarios())
def test_scenario_with_pyrit_scan(scenario_name: str, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Test each scenario runs successfully using pyrit_scan with its declared initializer list.

    Args:
        scenario_name: Name of the scenario to test (dynamically discovered).
    """
    if scenario_name in SCENARIO_SKIP_REASONS:
        pytest.skip(SCENARIO_SKIP_REASONS[scenario_name])
    initializers = _initializers_for(scenario_name)
    extra_args = _extra_args_for(scenario_name)
    target = _target_for(scenario_name)
    scenario_class = ScenarioRegistry.get_registry_singleton().get_class(scenario_name)
    dataset_args = (
        ["--max-objectives", str(SCENARIO_MAX_TOTAL.get(scenario_name, 1))]
        if any(parameter.name == "seed_groups" for parameter in scenario_class.supported_parameters())
        else []
    )
    result = pyrit_scan_main(
        [
            "run",
            scenario_name,
            "--initializers",
            *initializers,
            "--target",
            target,
            "--config-file",
            str(CONFIG_FILE),
            "--request-timeout",
            str(REQUEST_TIMEOUT_SECONDS),
            *dataset_args,
            "--log-level",
            "WARNING",
            # Any failure fails this test, so stop starting new attacks at the first one.
            "--error-policy",
            "fail_fast",
            *extra_args,
        ]
    )
    captured = capsys.readouterr()

    assert result == 0, (
        f"Scenario '{scenario_name}' failed with exit code {result}."
        f"\n\npyrit_scan stdout:\n{captured.out.rstrip() or '<empty>'}"
        f"\n\npyrit_scan stderr:\n{captured.err.rstrip() or '<empty>'}"
    )
