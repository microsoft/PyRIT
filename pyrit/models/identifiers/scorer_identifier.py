# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Strongly-typed projection of a scorer's identifier."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, ClassVar

from pydantic import Field

from pyrit.models.identifiers.component_identifier import ComponentIdentifier
from pyrit.models.identifiers.evaluation_markers import Evaluate
from pyrit.models.identifiers.param_markers import Param
from pyrit.models.identifiers.target_identifier import (  # noqa: TC001
    TargetIdentifier,  # runtime-required by Pydantic field annotations
)
from pyrit.models.parameter import ComponentType

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.models.identifiers.evaluation_markers import EvalMarker


class ScorerIdentifier(ComponentIdentifier):
    """
    Strongly-typed projection of a ``Scorer``'s ``ComponentIdentifier``.

    Promotes the ``scorer_type`` discriminator, the ``score_aggregator`` name, and
    the scorer's own child slots — ``prompt_target`` (an LLM target) and
    ``sub_scorers`` (nested scorers).

    Build markers (``Param.*``) declare how the child slots map to the scorer's
    constructor: ``prompt_target`` is an included parameter aliased to the
    ``chat_target`` constructor arg, and ``sub_scorers`` is an included parameter
    aliased to the composite scorer's ``scorers`` arg. Their identifier types make
    them references resolved by name from the target and scorer registries.

    The optional ``sub_scorers_order_independent`` param declares that the
    aggregation verdict does not depend on child order.

    A scorer's behavior lives mostly in undeclared params (prompts, rubrics,
    thresholds), so ``eval_keeps_undeclared_params`` makes ``Evaluate.Exclude()``
    drop only the excluded field, here ``require_refuses_condition``, from the eval hash.

    A source-backed scorer's ``source`` and ``trace_source`` constructor arguments
    are references resolved by name from the source registry, and a scorer's
    ``expansion_target`` (a second model, as in ``CyberSecEvalMitreScorer``) is
    resolved from the target registry. A wrapper scorer's ``scorer``,
    ``fallback_scorer``, ``text_capable_scorer``, ``image_capable_scorer`` and
    ``audio_scorer`` arguments are references resolved by name from the scorer
    registry. Their identities already sit in ``children`` (a wrapper's are its
    ``sub_scorers``), so they are declared in ``constructor_references`` rather than
    promoted to typed fields. Target references in ``constructor_references`` still
    use ``TargetIdentifier``'s eval projection and any marker declared in
    ``constructor_reference_eval_markers`` (so ``expansion_target`` ignores
    operational params and matches the default when behaviorally equal to
    ``prompt_target``). The registry does not check what kind of scorer a
    name resolves to; each wrapper is responsible for rejecting the wrong kind.
    """

    component_type: ClassVar[ComponentType | None] = ComponentType.SCORER
    constructor_references: ClassVar[Mapping[str, ComponentType]] = MappingProxyType(
        {
            "source": ComponentType.SOURCE,
            "trace_source": ComponentType.SOURCE,
            "expansion_target": ComponentType.TARGET,
            "scorer": ComponentType.SCORER,
            "fallback_scorer": ComponentType.SCORER,
            "text_capable_scorer": ComponentType.SCORER,
            "image_capable_scorer": ComponentType.SCORER,
            "audio_scorer": ComponentType.SCORER,
        }
    )
    constructor_reference_eval_markers: ClassVar[Mapping[str, EvalMarker]] = MappingProxyType(
        {"expansion_target": Evaluate.Include(omit_when_equal_to="prompt_target")}
    )
    eval_keeps_undeclared_params: ClassVar[bool] = True

    #: The scorer category (e.g., ``"true_false"`` or ``"float_scale"``).
    scorer_type: Annotated[str | None, Evaluate.Include()] = None
    #: Name of the aggregator function combining sub-scores (e.g., ``"AND_"``).
    score_aggregator: Annotated[str | None, Evaluate.Include()] = None
    #: Set when a ``SelfAskRefusalScorer`` judges only objectives that declare ``Refuses``.
    #: It selects which objectives the scorer accepts, not how it judges, so the scorer
    #: keeps the plain refusal scorer's eval hash and metrics.
    require_refuses_condition: Annotated[bool | None, Evaluate.Exclude()] = None
    #: Target an LLM-backed scorer calls (e.g., ``SelfAskScaleScorer``). The
    #: constructor arg is ``chat_target``, so the build marker aliases it.
    prompt_target: Annotated[TargetIdentifier | None, Evaluate.Include(), Param.Include(alias="chat_target")] = None
    #: Nested scorers a composite wraps, typed recursively. The composite
    #: constructor arg is ``scorers`` (a list), so the build marker aliases it.
    sub_scorers: Annotated[
        list[ScorerIdentifier],
        Evaluate.Include(unordered_when="sub_scorers_order_independent"),
        Param.Include(alias="scorers"),
    ] = Field(default_factory=list)
