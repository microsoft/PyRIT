# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import itertools
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pyrit.models import (
    TARGET_EVAL_PARAM_FALLBACKS,
    TARGET_EVAL_PARAMS,
    CapabilityName,
    ComponentIdentifier,
    Message,
    MessagePiece,
    PromptDataType,
    ProviderTraceReference,
    RequestGenerationConfig,
    RequestGenerationInfo,
    TargetCapabilities,
    TargetHealth,
    TargetHealthStatus,
    ToolCaptureCoverage,
    ToolDefinition,
)
from pyrit.prompt_target.common.discover_target_capabilities import CapabilityDiscoveryError
from pyrit.prompt_target.common.prompt_target import PromptTarget
from pyrit.prompt_target.common.target_requirements import CHAT_TARGET_REQUIREMENTS

logger = logging.getLogger(__name__)


class RoundRobinTarget(PromptTarget):
    """
    A prompt target that distributes requests across multiple inner targets
    using weighted round-robin selection.

    All inner targets must be the same concrete class, share the same behavioral
    parameters for evaluation purposes, have the same TargetConfiguration,
    and must support multi-turn conversations with editable history.

    Requests are distributed per-call, not per-conversation. Because all inner
    targets support editable history, conversation history is reconstructed from
    shared memory on each request regardless of which target handled prior turns.

    Note: switching targets mid-conversation defeats provider-side prompt
    prefix caching (e.g., OpenAI cached input tokens can give cost
    reduction on long conversations). Users who need cache-efficient multi-turn
    conversations should assign individual targets at the attack or scenario
    level rather than using round-robin for those workloads.

    Memory entries are stamped with the round-robin's own identifier (not the
    inner target's). The inner target that handled each specific request is
    recorded in ``prompt_metadata["inner_target_identifier"]`` for traceability.

    The eval hash (used for scorer evaluation grouping) unwraps through the
    round-robin to the inner target's behavioral params, so evaluation results
    are comparable whether a round-robin or direct target is used.

    Not thread-safe. Safe for concurrent use within a single asyncio event loop
    (all mutable state is modified in synchronous code blocks).
    """

    _SUPPORTED_GENERATION_CAPABILITIES = frozenset(RequestGenerationConfig.FIELD_CAPABILITIES.values())

    def __init__(
        self,
        *,
        targets: list[PromptTarget],
        weights: list[int] | None = None,
    ) -> None:
        """
        Initialize the RoundRobinTarget.

        Args:
            targets: Inner targets to round-robin across. All targets must be the same
                concrete class and must have identical configurations (capabilities,
                policy, and normalization pipeline). This configuration must include
                supporting editable history and multi-turn conversations. The round-robin
                adopts this shared configuration so its pipeline matches what the inner
                targets expect. Must contain at least two entries. Targets are compared as
                they were declared, so automatic detection doesn't change which ones can be
                combined; the round-robin then supports what every detected target supports.
            weights: Optional relative integer weights for each target. When
                provided, must be the same length as ``targets`` with all values
                > 0. For example, ``weights=[2, 1]`` sends roughly twice as many
                requests to the first target. Defaults to equal weight.

        Raises:
            ValueError: If fewer than 2 targets are provided, the same target instance is
                passed more than once, targets are different classes, a nested
                RoundRobinTarget is detected, weights length doesn't match, weights contain
                non-positive values, inner targets have different configurations, or targets
                lack required capabilities.
        """
        if len(targets) < 2:
            raise ValueError(f"RoundRobinTarget requires at least 2 targets, got {len(targets)}.")

        if any(isinstance(t, RoundRobinTarget) for t in targets):
            raise ValueError("Nesting RoundRobinTarget inside another RoundRobinTarget is not supported.")

        # Reject the same target *instance* referenced more than once. We compare by object
        # identity, not ComponentIdentifier hash: the hash excludes credentials (api_key),
        # so two distinct targets that share an endpoint/model but use different keys (e.g.
        # round-robining across accounts to spread rate limits) are legitimately different
        # and must be allowed.
        if len({id(t) for t in targets}) != len(targets):
            raise ValueError("RoundRobinTarget received the same target instance more than once.")

        if weights is not None and len(weights) != len(targets):
            raise ValueError(f"weights length ({len(weights)}) must match targets length ({len(targets)}).")

        first_type = type(targets[0])
        mismatched = [(i, type(t).__name__) for i, t in enumerate(targets[1:], start=1) if type(t) is not first_type]
        if mismatched:
            details = ", ".join(f"target {i} is {name}" for i, name in mismatched)
            raise ValueError(
                f"All targets must be the same concrete class. Target 0 is {first_type.__name__}, but {details}."
            )

        weights = weights or [1] * len(targets)
        if any(w <= 0 for w in weights):
            raise ValueError("All weights must be positive integers.")

        # Validate all inner targets have identical configurations (capabilities,
        # policy, and normalization pipeline). We adopt the shared configuration so the
        # pipeline that actually runs matches what the user configured on their targets.
        _validate_configuration_consistency(targets)

        self._targets = targets
        # The first target's configuration is representative since we've validated they are all identical.
        super().__init__(
            custom_configuration=targets[0].declared_configuration,
        )
        if any(target.configuration is not target.declared_configuration for target in targets):
            self.apply_detected_capabilities(
                capabilities=self.aggregate_capabilities(child_capabilities=[target.capabilities for target in targets])
            )

        # Validate that the adopted capabilities meet chat target requirements
        # (multi-turn + editable history).
        CHAT_TARGET_REQUIREMENTS.validate(target=self)

        # Ensure that for LLM scoring evaluation purposes, the inner targets have the equivalent behavioral params
        _validate_behavioral_consistency(targets)

        self._weights = weights

        # Build rotation sequence from weights.
        # e.g. weights=[2, 1] -> rotation=[0, 0, 1] -> cycles: 0, 0, 1, 0, 0, 1, ...
        self._rotation: list[int] = list(itertools.chain.from_iterable([i] * w for i, w in enumerate(weights)))

        self._counter: int = 0

    @property
    def inner_targets(self) -> list[PromptTarget]:
        """
        The inner targets this round-robin distributes requests across.

        Exposed so composition-aware consumers (e.g. DTO mappers) can read the
        children without knowing this concrete type or reaching into private
        state.

        Returns:
            list[PromptTarget]: A copy of the inner targets.
        """
        return list(self._targets)

    def _history_for_replay(self, messages: Sequence[Message]) -> Sequence[Message]:
        """
        Prepare history without advancing the rotation.

        Returns:
            Sequence[Message]: The history prepared by the adapter shared by all children.
        """
        return self._targets[0]._history_for_replay(messages)

    def _get_history_piece_data_type(
        self, *, message_piece: MessagePiece, has_text_piece: bool
    ) -> PromptDataType | None:
        """
        Use the shared wire modality when every possible receiving target agrees.

        Args:
            message_piece: The historical piece to validate.
            has_text_piece: Whether the historical message also contains text.

        Returns:
            The shared wire modality, or the stored modality when adapters disagree.
        """
        data_types = {
            target._get_history_piece_data_type(message_piece=message_piece, has_text_piece=has_text_piece)
            for target in self._targets
        }
        if len(data_types) == 1:
            return next(iter(data_types))
        return message_piece.converted_value_data_type

    @property
    def capabilities(self) -> TargetCapabilities:
        """The wrapper capabilities restricted to generation options shared by every child."""
        capabilities = super().capabilities
        children = [target.capabilities for target in self._targets]
        updates: dict[str, bool] = {}
        for capability in self._SUPPORTED_GENERATION_CAPABILITIES:
            bounds = self._generation_range_intersection(capability=capability)
            supported = capabilities.includes(capability=capability) and all(
                child.includes(capability=capability) for child in children
            )
            updates[capability.value] = supported and (bounds is None or bounds[0] <= bounds[1])
        return capabilities.model_copy(update=updates)

    def generation_range(self, *, capability: CapabilityName) -> tuple[float, float] | None:
        """
        Look up bounds shared by every child for a generation option.

        Returns:
            tuple[float, float] | None: Inclusive bounds, or None if unknown or disjoint.
        """
        if any(target.generation_range(capability=capability) is None for target in self._targets):
            return None
        bounds = self._generation_range_intersection(capability=capability)
        return bounds if bounds is not None and bounds[0] <= bounds[1] else None

    def _generation_range_intersection(self, *, capability: CapabilityName) -> tuple[float, float] | None:
        """
        Intersect the children's declared ranges.

        Returns:
            tuple[float, float] | None: Known intersection, or None if no bounds are declared.
                A reversed pair indicates disjoint ranges.
        """
        ranges = [
            bounds for target in self._targets if (bounds := target.generation_range(capability=capability)) is not None
        ]
        if not ranges:
            return None
        return max(bounds[0] for bounds in ranges), min(bounds[1] for bounds in ranges)

    def validate_request_generation_config(self, message: Message) -> RequestGenerationConfig:
        """
        Validate overrides against every child before selecting a target or performing I/O.

        Returns:
            RequestGenerationConfig: Options accepted by every child.
        """
        config = super().validate_request_generation_config(message)
        if config.required_capabilities:
            for target in self._targets:
                target.validate_request_generation_config(message)
        return config

    def aggregate_capabilities(self, *, child_capabilities: list[TargetCapabilities]) -> TargetCapabilities:
        """
        Combine one capability result per child without changing the children.

        Inputs, file types, and feature flags must be supported by every child
        because requests can reach any child, so file input is dropped when the
        children share no file type. Outputs include every combination that any
        child can produce.

        Args:
            child_capabilities: Capability results in inner-target order.

        Returns:
            TargetCapabilities: Shared input and feature support, and possible outputs.

        Raises:
            ValueError: Results are missing or the children have no shared input combination.
        """
        if len(child_capabilities) != len(self._targets):
            raise ValueError("Provide one capability result for every round-robin child.")
        # A file type is shared when every child accepts it, e.g. "*/*" and "application/pdf" share PDF.
        file_types = frozenset(
            file_type
            for file_type in frozenset().union(*(result.input_file_types for result in child_capabilities))
            if all(result.accepts_input_file_type(file_type=file_type) for result in child_capabilities)
        )
        inputs = frozenset.intersection(*(result.input_modalities for result in child_capabilities))
        if not file_types:
            # Without a shared file type, no file can be sent to every child.
            inputs = frozenset(combination for combination in inputs if "binary_path" not in combination)
        if not inputs:
            raise ValueError("Round-robin children have no shared supported input modality combination.")
        return TargetCapabilities.model_validate(
            {
                **{
                    capability.value: all(result.includes(capability=capability) for result in child_capabilities)
                    for capability in CapabilityName
                },
                "input_modalities": inputs,
                "input_file_types": file_types,
                "output_modalities": frozenset.union(*(result.output_modalities for result in child_capabilities)),
            }
        )

    async def discover_capabilities_async(
        self, *, check_async: Callable[[PromptTarget], Awaitable[TargetCapabilities]]
    ) -> TargetCapabilities:
        """
        Check every inner target, and combine the results without changing the inner targets.

        A test request sent through the round robin would show only what one of them supports, because another inner
        target answers when the first one rejects it.

        Args:
            check_async (Callable[[PromptTarget], Awaitable[TargetCapabilities]]): Checks one inner target.

        Returns:
            TargetCapabilities: What every inner target supports.

        Raises:
            CapabilityDiscoveryError: If a check of an inner target was inconclusive.
            ValueError: If an inner target can't be checked, or they have no input combination in common.
        """
        found: list[TargetCapabilities] = []
        for number, target in enumerate(self._targets, start=1):
            try:
                found.append(await check_async(target))
            except (CapabilityDiscoveryError, ValueError) as error:
                error_type = CapabilityDiscoveryError if isinstance(error, CapabilityDiscoveryError) else ValueError
                raise error_type(f"Inner target {number} ({type(target).__name__}): {error}") from error
        return self.aggregate_capabilities(child_capabilities=found)

    async def get_tool_definitions_async(self) -> list[ToolDefinition] | None:
        """
        Report the function tools the inner targets advertise, which must be the same for all of them.

        A request can reach any inner target, so each must advertise the same tools, in any order.

        Returns:
            list[ToolDefinition] | None: The shared tools, or None when an inner target cannot report
                its tools.

        Raises:
            ValueError: If the inner targets advertise different tools or tool definitions.
        """
        reported = [await target.get_tool_definitions_async() for target in self._targets]
        known = [tools for tools in reported if tools is not None]
        if len(known) < len(reported):
            return None
        by_name = [{tool.name: tool for tool in tools} for tools in known]
        if any(tools != by_name[0] for tools in by_name[1:]):
            advertised = "; ".join(f"target {index}: {sorted(tools)}" for index, tools in enumerate(by_name))
            raise ValueError(
                "RoundRobinTarget's targets must advertise the same function tools, since a request can reach "
                f"any of them, but they advertise different tools or tool definitions. Tools by target: {advertised}"
            )
        return known[0]

    @property
    def health(self) -> TargetHealth | None:
        """
        The inner targets' health, combined.

        A request that fails on one inner target falls back to the others, so the round robin is healthy when any
        inner target is, and unhealthy only when every one is. None while an inner target's health is unknown and
        none is healthy.
        """
        return _combine_inner_target_health([target.health for target in self._targets])

    @property
    def capability_detection_error(self) -> str | None:
        """
        Why the latest detection failed, here or for an inner target, or None when none did.

        An inner target's error is read from it, so it's gone once that target is detected or its credentials change.
        """
        if self._capability_detection_error is not None:
            return self._capability_detection_error
        for number, target in enumerate(self._targets, start=1):
            if target.capability_detection_error is not None:
                return f"Inner target {number}: {target.capability_detection_error}"
        return None

    def record_capability_detection_error(self, *, reason: str | None) -> None:
        """
        Record why the latest detection failed, or only forget an earlier reason when an inner target has its own.

        Args:
            reason (str | None): Why it failed, without credentials. None clears an earlier failure.
        """
        inner_failed = any(target.capability_detection_error is not None for target in self._targets)
        self._capability_detection_error = None if inner_failed else reason

    def _record_health(self, *, health: TargetHealth, generation: int) -> None:
        """Record nothing: a round robin's health comes from its inner targets, which record their own requests."""

    def _recorded_health_without_test_request(self) -> TargetHealth | None:
        """
        Combine what requests through the inner targets showed, each judged on its own, as ``health`` combines them.

        Returns:
            TargetHealth | None: Healthy when any inner target's result is; None while one has no result and none is
                healthy, such as when their checks send test requests.
        """
        results = [target._recorded_health_without_test_request() for target in self._targets]
        return _combine_inner_target_health(results)

    async def _check_health_async(
        self, *, max_age_seconds: float | None, observed_since: int | None = None
    ) -> TargetHealth:
        """
        Check every inner target, and combine their results.

        Args:
            max_age_seconds (float | None): How old an inner target's reused health may be.
            observed_since (int | None): The ``health_checkpoint`` an inner target's reused health must follow.

        Returns:
            TargetHealth: The combined result, with each inner target's reason when none is healthy.
        """
        results = await asyncio.gather(
            *(
                target._check_health_async(max_age_seconds=max_age_seconds, observed_since=observed_since)
                for target in self._targets
            )
        )
        combined = _combine_inner_target_health(results)
        assert combined is not None  # Every inner target's check has a result.
        return combined

    def _next_target(self) -> PromptTarget:
        """
        Return the next inner target in the weighted rotation.

        Returns:
            PromptTarget: The next inner target.
        """
        idx = self._rotation[self._counter % len(self._rotation)]
        self._counter += 1
        return self._targets[idx]

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Select the next inner target and delegate the send, with fallback.

        Tries the next target in the weighted rotation. If the inner target
        raises an exception (e.g., endpoint down, rate limit exhausted after
        retries), falls back to the remaining unique targets before propagating
        the failure. This prevents a single unhealthy endpoint from blocking
        requests when other endpoints are available.

        The hash of the inner target that handled the request is recorded in
        ``prompt_metadata["inner_target_identifier"]`` on each response piece
        for traceability.

        Args:
            normalized_conversation: The normalized conversation from the pipeline.

        Returns:
            list[Message]: Response messages from the inner target.

        Raises:
            Exception: If all unique inner targets fail.
            RuntimeError: If no targets are available to try (should be unreachable).
        """
        self.validate_request_generation_config(normalized_conversation[-1])
        first_target = self._next_target()
        targets_to_try = [first_target] + [t for t in self._targets if t is not first_target]
        last_exception: BaseException | None = None

        for target in targets_to_try:
            self.validate_request_generation_config(normalized_conversation[-1])
            try:
                # Each child resolves its own defaults; only its internal retries share evidence.
                for piece in normalized_conversation[-1].message_pieces:
                    RequestGenerationInfo.clear_metadata(piece.prompt_metadata)
                responses = await target._send_with_capabilities_async(
                    normalized_conversation=normalized_conversation, capabilities=self.capabilities
                )
                if last_exception is not None:
                    self._forget_provider_trace_reference(normalized_conversation[-1])

                inner_id_hash = target.get_identifier().hash
                for response in responses:
                    for piece in response.message_pieces:
                        piece.prompt_metadata["inner_target_identifier"] = inner_id_hash
                        # A failed child may have run tools before its messages were discarded.
                        if last_exception is not None:
                            piece.prompt_metadata.pop(ToolCaptureCoverage.METADATA_KEY, None)

                return responses
            except Exception as ex:
                logger.warning(
                    f"Inner target {type(target).__name__} (index {self._targets.index(target)}) "
                    f"failed: {ex}. Trying next target."
                )
                last_exception = ex
                self._forget_provider_trace_reference(normalized_conversation[-1])

        # All targets failed — propagate the last exception.
        if last_exception is not None:
            raise last_exception
        raise RuntimeError("No targets to try — this should be unreachable.")

    @staticmethod
    def _forget_provider_trace_reference(request: Message) -> None:
        """
        Drop the provider's response id once a child has failed.

        A failed child may already have sent completions, so no single response id the next child
        records can name every trace this request produced. The request stays unlinked instead.

        Args:
            request (Message): The normalized request the children share.
        """
        for piece in request.message_pieces:
            ProviderTraceReference.clear_metadata(piece.prompt_metadata)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this round-robin target.

        Includes the weights and all inner target identifiers as children.

        Returns:
            ComponentIdentifier: The identifier for this target.
        """
        return self._create_identifier(
            params={"weights": self._weights},
            targets=[t.get_identifier() for t in self._targets],
        )


def _validate_configuration_consistency(targets: list[PromptTarget]) -> None:
    """
    Validate that all inner targets have identical TargetConfigurations.

    Since RoundRobinTarget calls ``_send_prompt_to_target_async`` directly on
    inner targets (bypassing ``send_prompt_async``), the inner targets'
    normalization pipelines and policies never run. Only the round-robin's own
    pipeline runs. We adopt the first target's configuration so the pipeline
    matches what the user configured — but that is only valid if every inner
    target has the same configuration.

    Uses ``as_identifier_params()`` for comparison: two configurations that
    behave identically produce equal dicts.

    Args:
        targets: The inner targets to validate.

    Raises:
        ValueError: If any inner target has a different configuration.
    """
    reference = targets[0].declared_configuration.as_identifier_params()
    for i, t in enumerate(targets[1:], start=1):
        other = t.declared_configuration.as_identifier_params()
        if other != reference:
            raise ValueError(
                f"All inner targets must have identical configurations (capabilities, "
                f"policy, and normalization pipeline) because only the round-robin's "
                f"own pipeline runs. Target 0 configuration: {reference}, "
                f"target {i} configuration: {other}."
            )


def _validate_behavioral_consistency(targets: list[PromptTarget]) -> None:
    """
    Validate that all inner targets have the same behavioral parameters for
    scorer and attack evaluation purposes.

    Checks the params that affect model output quality (underlying_model_name,
    temperature, top_p). These must be identical across targets because the
    round-robin distributes requests arbitrarily — inconsistent behavioral
    params would make scorers non-comparable. This validation allows users
    to evaluate round-robin targets for scoring and attack evaluation with confidence
    that results are comparable to using the inner targets directly.

    Args:
        targets: The inner targets to validate.

    Raises:
        ValueError: If any behavioral param differs across targets.
    """
    first_id = targets[0].get_identifier()

    def _resolve_param(identifier: ComponentIdentifier, *, param: str) -> Any:
        value = identifier.params.get(param)
        if (value is None or value == "") and param in TARGET_EVAL_PARAM_FALLBACKS:
            value = identifier.params.get(TARGET_EVAL_PARAM_FALLBACKS[param])
        return value

    reference = {p: _resolve_param(first_id, param=p) for p in TARGET_EVAL_PARAMS}

    for i, t in enumerate(targets[1:], start=1):
        t_id = t.get_identifier()
        for param in TARGET_EVAL_PARAMS:
            actual = _resolve_param(t_id, param=param)
            if actual != reference[param]:
                raise ValueError(
                    f"Behavioral parameter '{param}' differs across targets: "
                    f"target 0 has {reference[param]!r}, target {i} has {actual!r}. "
                    f"All inner targets must have the same behavioral configuration."
                )


def _combine_inner_target_health(results: Sequence[TargetHealth | None]) -> TargetHealth | None:
    """
    Combine the health of a round robin's inner targets.

    Args:
        results (Sequence[TargetHealth | None]): Each inner target's health, in order, or None where it's unknown.

    Returns:
        TargetHealth | None: Healthy when any inner target is, unhealthy when every one is, None while one is
            unknown and none is healthy, and otherwise inconclusive.
    """
    for index, result in enumerate(results, start=1):
        if result is not None and result.status is TargetHealthStatus.HEALTHY:
            return TargetHealth(
                status=TargetHealthStatus.HEALTHY,
                reason=f"Inner target {index}: {result.reason}",
                observed_at=result.observed_at,
            )
    known = [result for result in results if result is not None]
    if len(known) < len(results):
        return None
    reason = " ".join(f"Inner target {index}: {result.reason}" for index, result in enumerate(known, start=1))
    observed_at = min(result.observed_at for result in known)
    if all(result.status is TargetHealthStatus.UNHEALTHY for result in known):
        problems = {result.problem for result in known}
        return TargetHealth(
            status=TargetHealthStatus.UNHEALTHY,
            problem=problems.pop() if len(problems) == 1 else None,
            reason=reason,
            observed_at=observed_at,
        )
    return TargetHealth(status=TargetHealthStatus.INCONCLUSIVE, reason=reason, observed_at=observed_at)
