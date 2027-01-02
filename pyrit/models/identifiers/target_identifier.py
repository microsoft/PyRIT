# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Strongly-typed projection of a target's identifier."""

from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import Field

from pyrit.common import AuthMode  # noqa: TC001  (runtime-required by Pydantic field annotations)
from pyrit.models.identifiers.component_identifier import ComponentIdentifier
from pyrit.models.identifiers.evaluation_markers import Evaluate
from pyrit.models.identifiers.param_markers import Param
from pyrit.models.parameter import ComponentType


class TargetIdentifier(ComponentIdentifier):
    """
    Strongly-typed projection of a ``PromptTarget``'s ``ComponentIdentifier``.

    Promotes the common target params to typed fields; any other params stay in
    ``params``. Message-handling capabilities are not part of identity and are not
    surfaced here. ``supported_auth_modes`` is the one non-identity fact surfaced:
    a ``Param.ClassAttr`` (``Evaluate.Exclude``) the registry reads off the class
    into ``TargetMetadata`` — never an identity input or a constructor argument.

    Promotes the one child slot a target owns in its own constructor:
    ``targets`` (inner targets of a multi-target like ``RoundRobinTarget``),
    typed recursively as ``TargetIdentifier``.

    ``Evaluate.*`` markers declare the behavioral projection used for the eval
    hash: operational params (``endpoint`` / ``model_name`` /
    ``max_requests_per_minute``) are excluded, ``underlying_model_name`` falls
    back to ``model_name``, and ``targets`` is a wrapper passthrough that is
    unwrapped so a multi-target hashes the same as its inner target.

    A setting counts toward evaluation only once it is declared here. That is
    deliberate: targets record many settings, some with content that does not affect
    evaluation (such as ``extra_body_parameters``), and forgetting to add one is
    better than equal targets that stop matching because one was not left out.
    """

    component_type: ClassVar[ComponentType | None] = ComponentType.TARGET

    #: Target endpoint URL.
    endpoint: Annotated[str | None, Evaluate.Exclude()] = None
    #: Model or deployment name used in API calls.
    model_name: Annotated[str | None, Evaluate.Exclude()] = None
    #: Underlying model name if different (e.g., "gpt-4o").
    underlying_model_name: Annotated[str | None, Evaluate.Include(fallback="model_name")] = None
    #: Temperature parameter for generation.
    temperature: Annotated[float | None, Evaluate.Include()] = None
    #: Top-p parameter for generation.
    top_p: Annotated[float | None, Evaluate.Include()] = None
    #: How much the model reasons before it answers (e.g., ``"high"``).
    reasoning_effort: Annotated[str | None, Evaluate.Include()] = None
    #: Maximum requests per minute.
    max_requests_per_minute: Annotated[int | None, Evaluate.Exclude()] = None
    #: Hash of the request a raw HTTP target sends (method, path, query, body and headers, without
    #: credentials), leaving out the deployment's scheme, host and port. Two such targets with
    #: different request policies, such as different judge instructions, do not behave the same,
    #: so the hash is part of evaluation. It is computed by the target, never a constructor argument.
    http_request_fingerprint: Annotated[str | None, Evaluate.Include(), Param.Exclude()] = None
    #: How an HTTP target handles error statuses. Results saved without it can be error pages that were
    #: scored as answers, so it is part of evaluation. It is set by the target, never a constructor argument.
    error_status_version: Annotated[int | None, Evaluate.Include(), Param.Exclude()] = None
    #: How a completion target stores output that the service's content filter stopped. Results saved without
    #: it can be filtered completions that were scored as answers, so it is part of evaluation. It is set by
    #: the target, never a constructor argument.
    content_filter_version: Annotated[int | None, Evaluate.Include(), Param.Exclude()] = None
    #: Inner targets of a multi-target (e.g., ``RoundRobinTarget``), typed
    #: recursively. An included constructor parameter (the ctor arg is also
    #: ``targets``, a list) resolved by name from the target registry.
    targets: Annotated[list[TargetIdentifier], Evaluate.Unwrap(), Param.Include()] = Field(default_factory=list)
    #: Auth modes this target type accepts, sourced from the ``supported_auth_modes``
    #: class attribute (not a constructor argument, not part of identity). Read by
    #: the registry so ``TargetMetadata`` can describe the class without building it.
    supported_auth_modes: Annotated[
        list[AuthMode] | None,
        Evaluate.Exclude(),
        Param.ClassAttr(attr_name="supported_auth_modes"),
    ] = None

    def get_model_or_class_names(self) -> list[str]:
        """
        Name what this target sends to, without duplicates.

        A target is named by its underlying model, or by its deployment or class where it records no model. A
        multi-target such as ``RoundRobinTarget`` gives the names of its inner targets.

        Returns:
            list[str]: The model, deployment, or class names.
        """
        if self.targets:
            return list(dict.fromkeys(name for target in self.targets for name in target.get_model_or_class_names()))
        return [self.underlying_model_name or self.model_name or self.class_name]

    @classmethod
    def get_multiline_parameter_names(cls) -> frozenset[str]:
        """
        Get target constructor parameters whose values require multiline controls.

        Returns:
            frozenset[str]: Multiline target constructor parameter names.
        """
        return super().get_multiline_parameter_names() | frozenset({"http_request"})

    @classmethod
    def get_identity_conflicting_parameter_names(cls) -> frozenset[str]:
        """
        Get target constructor parameters that override identity-based authentication.

        Returns:
            frozenset[str]: Identity-conflicting target constructor parameter names.
        """
        return super().get_identity_conflicting_parameter_names() | frozenset({"sas_token"})
