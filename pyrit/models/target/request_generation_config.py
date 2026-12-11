# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Generic, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from typing_extensions import TypeVar

from pyrit.models.target.target_capabilities import CapabilityName

if TYPE_CHECKING:
    from pyrit.models.messages.message import Message


def _validate_generation_range(value: tuple[float, float]) -> tuple[float, float]:
    """
    Validate inclusive generation parameter bounds.

    Returns:
        tuple[float, float]: The validated bounds.

    Raises:
        ValueError: The minimum exceeds the maximum.
    """
    if value[0] > value[1]:
        raise ValueError("Generation parameter minimum must not exceed maximum.")
    return value


GenerationRange = Annotated[tuple[FiniteFloat, FiniteFloat], AfterValidator(_validate_generation_range)]


class GrammarSpec(BaseModel):
    """
    A grammar that constrains the output of a single request.

    The ``name`` travels with the request so a target can recognize the constrained output without keeping
    per-request state on the target instance.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    name: Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")]
    definition: Annotated[str, Field(min_length=1)]
    syntax: Literal["lark", "regex"] = "lark"
    description: str | None = None

    @property
    def definition_sha256(self) -> str:
        """The SHA-256 of the grammar definition, so evidence can identify it without storing it twice."""
        return hashlib.sha256(self.definition.encode("utf-8")).hexdigest()


class RequestGenerationConfig(BaseModel):
    """Request-local generation options, independent of the target's configured defaults."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    METADATA_KEY: ClassVar[str] = "request_generation_config"
    FIELD_CAPABILITIES: ClassVar[dict[str, CapabilityName]] = {
        "temperature": CapabilityName.TEMPERATURE,
        "logprobs": CapabilityName.LOGPROBS,
        "top_logprobs": CapabilityName.LOGPROBS,
        "grammar": CapabilityName.GRAMMAR,
    }
    temperature: float | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(default=None, ge=0)
    grammar: GrammarSpec | None = None

    @model_validator(mode="after")
    def _validate_logprobs(self) -> Self:
        """
        Require log probabilities when requesting alternatives.

        Returns:
            Self: The validated configuration.

        Raises:
            ValueError: Alternatives were requested without enabling log probabilities.
        """
        if self.top_logprobs is not None and self.logprobs is not True:
            raise ValueError("top_logprobs requires logprobs=True.")
        return self

    @property
    def required_capabilities(self) -> frozenset[CapabilityName]:
        """The native capabilities required by non-null request options."""
        return frozenset(self.FIELD_CAPABILITIES[name] for name in self.model_dump(exclude_none=True))

    @classmethod
    def from_metadata(cls, *, metadata: dict[str, Any] | None) -> Self:
        """
        Read generation options from the canonical metadata envelope.

        Returns:
            RequestGenerationConfig: Missing or null options mean no override.

        Raises:
            ValueError: Options are invalid.
        """
        metadata = metadata or {}
        value = metadata.get(cls.METADATA_KEY)
        return cls() if value is None else cls.model_validate(value)

    @classmethod
    def from_message(cls, message: Message) -> Self:
        """
        Read all current pieces.

        Returns:
            RequestGenerationConfig: The common non-null value for each selected option.

        Raises:
            ValueError: The pieces specify conflicting values for an option.
        """
        options: dict[str, Any] = {}
        for piece in message.message_pieces:
            config = cls.from_metadata(metadata=piece.prompt_metadata)
            for name, value in config.model_dump(exclude_none=True).items():
                if name in options and options[name] != value:
                    raise ValueError(f"Conflicting request {name} values across current message pieces.")
                options[name] = value
        return cls.model_validate(options)

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize only explicitly selected options into the canonical envelope.

        Returns:
            dict[str, Any]: Metadata fragment, empty for an unset override.
        """
        options = self.model_dump(mode="json", exclude_none=True)
        return {self.METADATA_KEY: options} if options else {}

    @classmethod
    def clear_metadata(cls, metadata: dict[str, Any]) -> None:
        """Remove request options without touching unrelated metadata."""
        metadata.pop(cls.METADATA_KEY, None)


_ResolvedValueT = TypeVar("_ResolvedValueT", default=float)


class ParameterResolution(BaseModel, Generic[_ResolvedValueT]):
    """
    The requested value, submitted parameter, and origin of that parameter.

    The value type defaults to ``float``; ``RequestGenerationInfo`` declares the type of each option.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    requested: _ResolvedValueT | None
    resolved: _ResolvedValueT | None
    source: Literal["request", "target_default", "provider_default"]


class GrammarResolution(BaseModel):
    """The grammar a target submitted for one request."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    name: str
    syntax: Literal["lark", "regex"]
    definition_sha256: str

    @classmethod
    def from_spec(cls, spec: GrammarSpec) -> GrammarResolution:
        """
        Describe the grammar a request selected.

        Returns:
            GrammarResolution: The name, syntax, and definition digest of the grammar.
        """
        return cls(name=spec.name, syntax=spec.syntax, definition_sha256=spec.definition_sha256)


class RequestGenerationInfo(BaseModel):
    """Framework-authored generation evidence for one logical send, not a provider success claim."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    METADATA_KEY: ClassVar[str] = "_pyrit_generation"
    temperature: ParameterResolution[float]
    logprobs: ParameterResolution[bool] | None = None
    top_logprobs: ParameterResolution[int] | None = None
    grammar: GrammarResolution | None = None
    request_piece_ids: tuple[str, ...] = ()

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize evidence separately from caller-authored request options.

        Returns:
            dict[str, Any]: JSON-compatible evidence metadata.
        """
        excluded = {name for name in ("logprobs", "top_logprobs", "grammar") if getattr(self, name) is None}
        return {self.METADATA_KEY: self.model_dump(mode="json", exclude=excluded)}

    @classmethod
    def from_metadata(cls, *, metadata: dict[str, Any] | None) -> Self | None:
        """
        Read framework-authored evidence from the canonical metadata envelope.

        Returns:
            RequestGenerationInfo | None: Evidence, or None for unrecorded messages.

        Raises:
            ValueError: Evidence is malformed.
        """
        metadata = metadata or {}
        value = metadata.get(cls.METADATA_KEY)
        return cls._from_record(value) if value is not None else None

    @classmethod
    def clear_metadata(cls, metadata: dict[str, Any]) -> None:
        """Remove evidence before a new send or response association."""
        metadata.pop(cls.METADATA_KEY, None)

    @classmethod
    def _from_record(cls, value: Any) -> Self:
        # JSON represents tuples as arrays; validate all other fields strictly.
        if isinstance(value, dict) and isinstance(value.get("request_piece_ids"), list):
            value = {**value, "request_piece_ids": tuple(value["request_piece_ids"])}
        return cls.model_validate(value)
