# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Strongly-typed projection of an attack strategy's identifier."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from pyrit.models.identifiers.component_identifier import ComponentIdentifier
from pyrit.models.identifiers.converter_identifier import (  # noqa: TC001
    ConverterIdentifier,  # runtime-required by Pydantic field annotations
)
from pyrit.models.identifiers.evaluation_markers import Evaluate
from pyrit.models.identifiers.param_markers import Param
from pyrit.models.identifiers.scorer_identifier import (  # noqa: TC001
    ScorerIdentifier,  # runtime-required by Pydantic field annotations
)
from pyrit.models.identifiers.target_identifier import (  # noqa: TC001
    TargetIdentifier,  # runtime-required by Pydantic field annotations
)


class AttackIdentifier(ComponentIdentifier):
    """
    Strongly-typed projection of an ``AttackStrategy``'s ``ComponentIdentifier``.

    Promotes the effective adversarial system/seed prompts and the attack's own
    child slots — objective target, adversarial chat target, objective scorer,
    custom refusal scorer, and the request/response converter pipelines.

    ``Evaluate.*`` markers: ``objective_target`` is restricted to ``temperature`` and
    ``reasoning_effort`` for the eval hash (its class and other behavioral params do not
    affect grouping at the objective slot), ``objective_scorer`` is excluded entirely, and
    ``refusal_scorer`` is included so its nested ``prompt_target`` inherits
    ``ScorerIdentifier``'s operational-field filtering.

    ``Param.Include`` makes ``objective_target`` a build-time target reference.
    ``Param.Exclude`` keeps effective configuration fields out of build references;
    callers supply those through the attack's typed configurations.
    """

    #: Effective adversarial system prompt text, if the strategy uses one.
    adversarial_system_prompt: Annotated[str | None, Evaluate.Include(), Param.Exclude()] = None
    #: Effective adversarial seed prompt text, if the strategy uses one.
    adversarial_seed_prompt: Annotated[str | None, Evaluate.Include(), Param.Exclude()] = None
    #: Effective per-turn adversarial prompt template text, if the strategy uses one.
    adversarial_prompt_template: Annotated[str | None, Evaluate.Include(), Param.Exclude()] = None
    #: ``False`` when the adversarial chat does not see scorer rationales; omitted when enabled (the default).
    use_score_as_feedback: Annotated[bool | None, Evaluate.Include(), Param.Exclude()] = None
    #: The objective target the attack drives.
    objective_target: Annotated[
        TargetIdentifier | None,
        Evaluate.Include(only_params=frozenset({"temperature", "reasoning_effort"})),
        Param.Include(),
    ] = None
    #: The adversarial chat target, if the strategy uses one.
    adversarial_chat: Annotated[TargetIdentifier | None, Evaluate.Include(), Param.Exclude()] = None
    #: The objective scorer, if the strategy uses one.
    objective_scorer: Annotated[ScorerIdentifier | None, Evaluate.Exclude(), Param.Exclude()] = None
    #: Custom refusal scorer used to steer attack control flow, if the strategy configures one.
    refusal_scorer: Annotated[ScorerIdentifier | None, Evaluate.Include(), Param.Exclude()] = None
    #: Request-side converter pipeline.
    request_converters: Annotated[list[ConverterIdentifier], Evaluate.Include(), Param.Exclude()] = Field(
        default_factory=list
    )
    #: Response-side converter pipeline.
    response_converters: Annotated[list[ConverterIdentifier], Evaluate.Include(), Param.Exclude()] = Field(
        default_factory=list
    )
