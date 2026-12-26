# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The technique of the garak ports whose datasets hold complete requests."""

from __future__ import annotations

from pyrit.executor.attack import PromptSendingAttack
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory

#: Sends each stored request as written.
DIRECT_FACTORY = AttackTechniqueFactory(
    name="direct",
    attack_class=PromptSendingAttack,
    technique_tags=["single_turn"],
    supports_additional_request_converters=True,
)
