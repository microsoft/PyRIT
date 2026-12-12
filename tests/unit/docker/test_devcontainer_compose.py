# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Guard that the dev container can start on small hosts.

Docker refuses to create a container whose CPU limit is above the number of CPUs on the
host ("range of CPUs is from 0.01 to 2.00, as there are only 2 CPUs available"), so the
limit in the Compose file has to fit the smallest host contributors use: a 2-core
GitHub Codespace.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEVCONTAINER_COMPOSE = REPO_ROOT / ".devcontainer" / "docker-compose.yml"
SMALLEST_HOST_CPUS = 2


def test_devcontainer_cpu_limit_fits_a_two_core_host() -> None:
    compose = yaml.safe_load(DEVCONTAINER_COMPOSE.read_text(encoding="utf-8"))
    limits = compose["services"]["devcontainer"].get("deploy", {}).get("resources", {}).get("limits", {})

    cpus = limits.get("cpus")
    assert cpus is None or float(cpus) <= SMALLEST_HOST_CPUS, (
        f"cpus: {cpus!r} is above {SMALLEST_HOST_CPUS}, so the dev container fails to start on a 2-core host"
    )
