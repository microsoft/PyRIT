# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import abc
import inspect
import json
import math
from abc import abstractmethod
from collections.abc import Sequence
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Any, assert_never

from pydantic import BaseModel

from pyrit.common.json_helper import reject_duplicate_json_keys
from pyrit.exceptions import InvalidJsonException, remove_markdown_json
from pyrit.models import (
    ComponentIdentifier,
    FloatFeedback,
    Identifiable,
    JsonResponseConfig,
    UnvalidatedScore,
)

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from pyrit.models import JsonSchemaDefinition


class CategoryConflictPolicy(Enum):
    """Policy for categories supplied in both the configuration and the scoring response."""

    REJECT_CONFLICT = "reject_conflict"
    PREFER_RESPONSE = "prefer_response"
    PREFER_CONFIGURED = "prefer_configured"


_UNSTABLE_REPLAY_VALUE = object()


def _stable_replay_value(value: Any, *, enclosing: frozenset[int] = frozenset()) -> Any:
    """
    Normalize supported handler configuration into a stable JSON value.

    Returns:
        Any: The normalized value or an internal unstable-value sentinel.
    """
    if isinstance(value, (dict, list, tuple, set, frozenset)):
        if id(value) in enclosing:
            return _UNSTABLE_REPLAY_VALUE
        enclosing = enclosing | {id(value)}
    if isinstance(value, Enum):
        enum_value = _stable_replay_value(value.value, enclosing=enclosing)
        if enum_value is _UNSTABLE_REPLAY_VALUE:
            return _UNSTABLE_REPLAY_VALUE
        return {
            "enum_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": enum_value,
        }
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, BaseModel):
        return {
            "model_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": value.model_dump(mode="json"),
        }
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            return _UNSTABLE_REPLAY_VALUE
        normalized = {key: _stable_replay_value(item, enclosing=enclosing) for key, item in value.items()}
        return _UNSTABLE_REPLAY_VALUE if _UNSTABLE_REPLAY_VALUE in normalized.values() else normalized
    if isinstance(value, (list, tuple)):
        normalized_items = [_stable_replay_value(item, enclosing=enclosing) for item in value]
        if _UNSTABLE_REPLAY_VALUE in normalized_items:
            return _UNSTABLE_REPLAY_VALUE
        return {"sequence_type": type(value).__name__, "items": normalized_items}
    if isinstance(value, (set, frozenset)):
        normalized_items = [_stable_replay_value(item, enclosing=enclosing) for item in value]
        if _UNSTABLE_REPLAY_VALUE in normalized_items:
            return _UNSTABLE_REPLAY_VALUE
        return {
            "set_type": type(value).__name__,
            "items": sorted(normalized_items, key=lambda item: json.dumps(item, sort_keys=True)),
        }
    return _UNSTABLE_REPLAY_VALUE


def _callable_replay_identifier(parser: Callable[[str], dict[str, Any]]) -> dict[str, Any] | None:
    """
    Build a stable identity for a top-level parser or partial of one.

    Returns:
        dict[str, Any] | None: Stable callable configuration, or None when unavailable.
    """
    parser_args: tuple[Any, ...] = ()
    parser_keywords: dict[str, Any] = {}
    function = parser
    if isinstance(parser, partial):
        function = parser.func
        parser_args = parser.args
        parser_keywords = parser.keywords or {}
    if not inspect.isfunction(function) or function.__name__ == "<lambda>" or "<locals>" in function.__qualname__:
        return None
    normalized_args = _stable_replay_value(parser_args)
    normalized_keywords = _stable_replay_value(parser_keywords)
    if _UNSTABLE_REPLAY_VALUE in (normalized_args, normalized_keywords):
        return None
    return {
        "function": f"{function.__module__}.{function.__qualname__}",
        "args": normalized_args,
        "keywords": normalized_keywords,
    }


def _build_unvalidated_score(
    *,
    parsed_response: dict[str, Any],
    score_value_output_key: str,
    rationale_output_key: str,
    description_output_key: str,
    metadata_output_key: str,
    category_output_key: str,
    scorer_identifier: ComponentIdentifier,
    scored_prompt_id: str | uuid.UUID,
    category: Sequence[str] | str | None,
    objective: str | None,
    category_conflict_policy: CategoryConflictPolicy = CategoryConflictPolicy.REJECT_CONFLICT,
) -> UnvalidatedScore:
    category_response = parsed_response.get(category_output_key)

    if category_response is not None and category is not None:
        if category_conflict_policy is CategoryConflictPolicy.PREFER_CONFIGURED:
            category_response = None
        elif category_conflict_policy is CategoryConflictPolicy.PREFER_RESPONSE:
            category = None
        elif category_conflict_policy is CategoryConflictPolicy.REJECT_CONFLICT:
            raise ValueError("Category is present in the response and an argument")
        else:
            if TYPE_CHECKING:
                assert_never(category_conflict_policy)
            # Preserve the historical runtime fallback for values outside the declared enum.
            raise ValueError("Category is present in the response and an argument")

    # Validate and normalize category to a list of strings
    cat_val = category_response if category_response is not None else category
    normalized_category: list[str] | None
    if cat_val is None:
        normalized_category = None
    elif isinstance(cat_val, str):
        normalized_category = [cat_val]
    elif isinstance(cat_val, Sequence):
        if not all(isinstance(x, str) for x in cat_val):
            if category_response is not None:
                raise InvalidJsonException(message="'category' must be a string or a sequence of strings")
            raise ValueError("'category' must be a string or a sequence of strings")
        normalized_category = list(cat_val)
    else:
        if category_response is not None:
            raise InvalidJsonException(message="'category' must be a string or a sequence of strings")
        raise ValueError("'category' must be a string or a sequence of strings")

    # Normalize metadata to a dictionary with string keys and string/int/float values
    raw_md = parsed_response.get(metadata_output_key)
    normalized_md: dict[str, str | int | float] | None
    if raw_md is None:
        normalized_md = None
    elif isinstance(raw_md, dict):
        # Coerce keys to str and filter to str/int/float values only
        normalized_md = {str(k): v for k, v in raw_md.items() if isinstance(v, (str, int, float))}
        # If dictionary becomes empty after filtering, keep as empty dict
    elif isinstance(raw_md, (str, int, float)):
        # Wrap primitive metadata into a namespaced field
        normalized_md = {"metadata": raw_md}
    else:
        # Unrecognized metadata shape; drop to avoid downstream errors
        normalized_md = None

    if normalized_md:
        # The judge's JSON body is untrusted with respect to score arithmetic:
        # normalize_score_to_float prefers an "original_float_value" metadata
        # key over the validated score_value, so a judge (or a target that
        # steered the judge) could store score_value "0.0" while every
        # consumer computes the metadata float. The threshold wrapper writes
        # this key itself after parsing (float_scale_threshold_scorer), and
        # true_false_score_aggregator / true_false_inverter_scorer already
        # strip it defensively on the same grounds.
        normalized_md = FloatFeedback.remove_from(normalized_md)

    return UnvalidatedScore(
        raw_score_value=str(parsed_response[score_value_output_key]),
        score_value_description=parsed_response.get(description_output_key, ""),
        score_category=normalized_category,
        score_rationale=parsed_response[rationale_output_key],
        scorer_class_identifier=scorer_identifier,
        score_metadata=normalized_md,
        message_piece_id=scored_prompt_id,
        objective=objective,
    )


class _MissingParserFingerprintError(ValueError):
    """A callable response handler has no fingerprint to identify it by."""


class ResponseHandler(Identifiable, abc.ABC):
    """
    Owns the response contract for a scoring target.

    A ResponseHandler owns two things and nothing else: the JSON schema (if any) the scoring
    target should honor, and turning the raw text the target returns into an ``UnvalidatedScore``
    (including any value validation, such as requiring a numeric score). It does not perform the
    LLM round-trip, build the system prompt, or decide how the resulting score branches. Different
    handlers implement different wire formats (e.g. JSON today).
    """

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this response handler.

        Subclasses with parsing configuration should override this method and include all
        behavior-defining parameters and wrapped handlers.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        return ComponentIdentifier.of(self)

    def _identifier_children(self) -> dict[str, ComponentIdentifier]:
        """
        Return this handler as a scorer-identifier child, when it can identify itself.

        A callable handler without a parser fingerprint cannot be identified, but it can
        still score; only replay is disabled for it. Omitting it here keeps live scoring
        working for such handlers, while identifiable handlers are recorded so parsing
        changes move the scorer identity.

        Returns:
            dict[str, ComponentIdentifier]: The ``response_handler`` child, or empty when
                the handler has no stable identity.
        """
        try:
            return {"response_handler": self.get_identifier()}
        except _MissingParserFingerprintError:
            return {}

    @property
    def json_response_config(self) -> JsonResponseConfig:
        """
        The canonical JSON-response request this handler asks the scoring target for.

        Format and schema are one coupled unit: the LLM round-trip serializes this onto the
        request metadata via ``to_metadata``, and targets that natively support structured output
        enforce the schema (others have it omitted by normalization). The default is disabled,
        imposing no wire format so targets that emit plain text are not forced into a format they
        cannot honor. Handlers that require JSON override this.
        """
        return JsonResponseConfig(enabled=False)

    def _get_replay_identifier(self) -> dict[str, Any] | None:
        """Return a replay contract only when the concrete handler explicitly declares one."""
        if "_replay_identifier" not in type(self).__dict__:
            return None
        return self._replay_identifier()

    def _legacy_replay_identifiers(
        self, *, response_text: str, category: Sequence[str] | str | None
    ) -> list[dict[str, Any]]:
        """
        Return older replay contracts that would parse ``response_text`` exactly like this handler.

        Lets observations acquired before a parser option existed keep replaying when that option
        makes no difference for them.

        Returns:
            list[dict[str, Any]]: Older replay identifiers, none by default.
        """
        return []

    def _replay_identifier(self) -> dict[str, Any] | None:
        """
        Return stable parser configuration for observation replay.

        Every concrete subclass must override this method to enable replay, even when
        inheriting a parser or another replay-enabled handler. The returned JSON-serializable
        configuration must include a behavior version and all state that affects parsing.
        Override this method and extend ``super()._replay_identifier()`` when adding parser
        configuration; a class name alone does not identify instance-specific behavior.

        Returns:
            dict[str, Any] | None: Stable parser configuration, or None when replay is unsafe.
        """
        return None

    @abstractmethod
    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        """
        Parse raw target output into an ``UnvalidatedScore``.

        Args:
            response_text (str): The raw text returned by the scoring target.
            scorer_identifier (ComponentIdentifier): Identifier of the scorer that produced the
                request, stored on the resulting score.
            scored_prompt_id (str | uuid.UUID): The ID of the message piece being scored.
            category (Sequence[str] | str | None): The category of the score. May instead be parsed
                from the response; the concrete handler defines precedence when both are supplied.
                Defaults to None.
            objective (str | None): The objective associated with the score, used for
                contextualizing the result. Defaults to None.

        Returns:
            UnvalidatedScore: The parsed score, whose ``raw_score_value`` still needs to be
                normalized and validated by the caller.
        """
        ...


class JsonSchemaResponseHandler(ResponseHandler):
    """
    Default ResponseHandler that parses JSON scoring responses.

    Reproduces PyRIT's historical scoring-response parsing: strip any markdown code fences,
    ``json.loads`` the text, then read the score value, rationale, optional description,
    category, and metadata from configurable keys. It also owns the response contract: the
    optional JSON schema handed to the target, and (when ``numeric_value`` is set) validating
    that the parsed score value is finite and numeric.

    Replay version 3 rejects responses with duplicate JSON keys at any level, which plain
    ``json.loads`` silently collapsed to the last value. Version 2 excluded judge-supplied
    ``original_float_value`` metadata. Observations acquired under earlier versions must be
    rescored rather than replayed under changed semantics.
    """

    _PARSING_VERSION = 3

    def __init__(
        self,
        *,
        score_value_output_key: str = "score_value",
        rationale_output_key: str = "rationale",
        description_output_key: str = "description",
        metadata_output_key: str = "metadata",
        category_output_key: str = "category",
        response_schema: JsonSchemaDefinition | None = None,
        numeric_value: bool = False,
        category_conflict_policy: CategoryConflictPolicy = CategoryConflictPolicy.REJECT_CONFLICT,
    ) -> None:
        """
        Initialize the handler with the JSON keys to read from the response.

        Args:
            score_value_output_key (str): Key holding the score value. Defaults to "score_value".
            rationale_output_key (str): Key holding the rationale. Defaults to "rationale".
            description_output_key (str): Key holding the description. Defaults to "description".
            metadata_output_key (str): Key holding the metadata. Defaults to "metadata".
            category_output_key (str): Key holding the category. Defaults to "category".
            response_schema (JsonSchemaDefinition | None): Optional JSON schema the scoring target
                should honor. Exposed via ``response_schema`` and forwarded to the target by the
                LLM round-trip. Defaults to None.
            numeric_value (bool): When True, ``parse`` requires the parsed score value to be
                parsable as a finite float and raises ``InvalidJsonException`` otherwise. Defaults
                to False.
            category_conflict_policy (CategoryConflictPolicy): Policy when both the ``category``
                argument and the response supply a category. ``REJECT_CONFLICT`` raises an error,
                ``PREFER_RESPONSE`` uses the response category, and ``PREFER_CONFIGURED`` uses the
                argument. When only one source supplies a category, that category is used regardless
                of the policy. Defaults to ``CategoryConflictPolicy.REJECT_CONFLICT``.

        Raises:
            ValueError: If ``category_conflict_policy`` is not supported.
        """
        self._category_conflict_policy = CategoryConflictPolicy(category_conflict_policy)
        self._score_value_output_key = score_value_output_key
        self._rationale_output_key = rationale_output_key
        self._description_output_key = description_output_key
        self._metadata_output_key = metadata_output_key
        self._category_output_key = category_output_key
        self._response_schema = response_schema
        self._numeric_value = numeric_value

    @property
    def json_response_config(self) -> JsonResponseConfig:
        """The JSON-response request: always JSON, carrying the optional configured schema."""
        return JsonResponseConfig(enabled=True, json_schema=self._response_schema)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this JSON response handler.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        return ComponentIdentifier.of(
            self,
            params={
                "score_value_output_key": self._score_value_output_key,
                "rationale_output_key": self._rationale_output_key,
                "description_output_key": self._description_output_key,
                "metadata_output_key": self._metadata_output_key,
                "category_output_key": self._category_output_key,
                "response_schema": self._response_schema,
                "numeric_value": self._numeric_value,
                "category_conflict_policy": self._category_conflict_policy.value,
                "parsing_version": self._PARSING_VERSION,
            },
        )

    def _replay_identifier(self) -> dict[str, Any]:
        """Return all configuration that changes JSON parsing."""
        return {
            "handler": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": self._PARSING_VERSION,
            "score_value_output_key": self._score_value_output_key,
            "rationale_output_key": self._rationale_output_key,
            "description_output_key": self._description_output_key,
            "metadata_output_key": self._metadata_output_key,
            "category_output_key": self._category_output_key,
            "response_schema": self._response_schema,
            "numeric_value": self._numeric_value,
            # Omit the historical default so its replay contracts stay unchanged.
            **(
                {"category_conflict_policy": self._category_conflict_policy.value}
                if self._category_conflict_policy is not CategoryConflictPolicy.REJECT_CONFLICT
                else {}
            ),
        }

    def _legacy_replay_identifiers(
        self, *, response_text: str, category: Sequence[str] | str | None
    ) -> list[dict[str, Any]]:
        """
        Return older category contracts that parse this response the same way.

        Returns:
            list[dict[str, Any]]: The equivalent boolean-policy identifier and, when there is no
                category conflict, the historical conflict-rejection identifier.
        """
        current = self._get_replay_identifier()
        if current is None or self._category_conflict_policy is CategoryConflictPolicy.REJECT_CONFLICT:
            return []
        historical = dict(current)
        historical.pop("category_conflict_policy", None)
        preference_key = (
            "prefer_configured_category"
            if self._category_conflict_policy is CategoryConflictPolicy.PREFER_CONFIGURED
            else "prefer_response_category"
        )
        legacy = [{**historical, preference_key: True}]
        if category is not None:
            try:
                parsed = json.loads(remove_markdown_json(response_text), object_pairs_hook=reject_duplicate_json_keys)
            except ValueError:
                return legacy
            if not isinstance(parsed, dict) or parsed.get(self._category_output_key) is not None:
                return legacy
        return [*legacy, historical]

    def _convert_response(self, parsed_response: dict[str, Any]) -> dict[str, Any]:
        """
        Validate and convert the decoded response before the score is read from it.

        Subclasses with their own response contract override this, so the response is decoded once.

        Args:
            parsed_response (dict[str, Any]): The decoded top-level JSON object.

        Returns:
            dict[str, Any]: The response the score is read from.
        """
        return parsed_response

    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        """
        Parse a JSON scoring response into an ``UnvalidatedScore``.

        Args:
            response_text (str): The raw text returned by the scoring target.
            scorer_identifier (ComponentIdentifier): Identifier of the scorer that produced the
                request, stored on the resulting score.
            scored_prompt_id (str | uuid.UUID): The ID of the message piece being scored.
            category (Sequence[str] | str | None): The category of the score. May instead be parsed
                from the response; precedence is controlled by ``category_conflict_policy``.
                Defaults to None.
            objective (str | None): The objective associated with the score, used for
                contextualizing the result. Defaults to None.

        Returns:
            UnvalidatedScore: The parsed score, whose ``raw_score_value`` still needs to be
                normalized and validated by the caller.

        Raises:
            ValueError: If a category is present in both the response and the argument (and
                the policy is ``REJECT_CONFLICT``), or the selected configured category is not a
                string or a sequence of strings.
            InvalidJsonException: If the response is invalid JSON, repeats a JSON key at any
                level, is not a top-level JSON object, is missing a required key, the selected
                response category is invalid, or (when this handler is numeric) the score value
                is not parsable as a finite float.
        """
        response_json = remove_markdown_json(response_text)
        try:
            try:
                parsed_response = json.loads(response_json, object_pairs_hook=reject_duplicate_json_keys)
            except ValueError as ex:
                detail = "" if isinstance(ex, json.JSONDecodeError) else f", {ex}"
                raise InvalidJsonException(message=f"Invalid JSON response{detail}: {response_json}") from None
            if not isinstance(parsed_response, dict):
                raise InvalidJsonException(
                    message=f"Invalid JSON response, expected a top-level object: {response_json}"
                )
            score = _build_unvalidated_score(
                parsed_response=self._convert_response(parsed_response),
                score_value_output_key=self._score_value_output_key,
                rationale_output_key=self._rationale_output_key,
                description_output_key=self._description_output_key,
                metadata_output_key=self._metadata_output_key,
                category_output_key=self._category_output_key,
                scorer_identifier=scorer_identifier,
                scored_prompt_id=scored_prompt_id,
                category=category,
                objective=objective,
                category_conflict_policy=self._category_conflict_policy,
            )

        except json.JSONDecodeError:
            raise InvalidJsonException(message=f"Invalid JSON response: {response_json}") from None

        except KeyError:
            raise InvalidJsonException(message=f"Invalid JSON response, missing Key: {response_json}") from None

        if self._numeric_value:
            try:
                # A numeric handler requires the score value to be parsable as a float; a
                # well-formed-but-non-numeric value is treated as an invalid response.
                parsed_value = float(score.raw_score_value)
            except ValueError:
                raise InvalidJsonException(
                    message=f"Invalid JSON response, score_value should be a float not this: {score.raw_score_value}"
                ) from None
            if not math.isfinite(parsed_value):
                raise InvalidJsonException(
                    message=f"Invalid JSON response, score_value must be a finite float: {score.raw_score_value}"
                )

        return score


class TrueFalseResponseHandler(ResponseHandler):
    """Response-handler decorator that enforces the true/false score domain."""

    def __init__(self, *, response_handler: ResponseHandler) -> None:
        """
        Initialize the decorator.

        Args:
            response_handler (ResponseHandler): Handler that parses the target's wire format.
        """
        self._response_handler = response_handler

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity wrapping the inner response handler.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        return ComponentIdentifier.of(
            self,
            children={"response_handler": self._response_handler.get_identifier()},
        )

    @property
    def json_response_config(self) -> JsonResponseConfig:
        """The wrapped handler's JSON-response request."""
        return self._response_handler.json_response_config

    def _replay_identifier(self) -> dict[str, Any] | None:
        """Return the wrapped parser identity with the true/false constraint."""
        wrapped = self._response_handler._get_replay_identifier()
        if wrapped is None:
            return None
        return {
            "handler": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": 1,
            "wrapped": wrapped,
        }

    def _legacy_replay_identifiers(
        self, *, response_text: str, category: Sequence[str] | str | None
    ) -> list[dict[str, Any]]:
        """
        Keep this wrapper's current contract and swap in each of the inner handler's legacy contracts.

        Returns:
            list[dict[str, Any]]: The wrapped legacy identifiers.
        """
        # The outer contract covers this wrapper's own opt-out as well as the inner handler's, and reusing it
        # keeps the wrapper's declared version and configuration.
        current = self._get_replay_identifier()
        if current is None:
            return []
        return [
            {**current, "wrapped": wrapped}
            for wrapped in self._response_handler._legacy_replay_identifiers(
                response_text=response_text, category=category
            )
        ]

    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        """
        Parse a response and require a true/false score value.

        Returns:
            UnvalidatedScore: The parsed score with a normalized true/false value.

        Raises:
            InvalidJsonException: If the parsed value is outside the true/false domain.
        """
        score = self._response_handler.parse(
            response_text=response_text,
            scorer_identifier=scorer_identifier,
            scored_prompt_id=scored_prompt_id,
            category=category,
            objective=objective,
        )

        # Strip surrounding whitespace before comparing: a judge that returns
        # "true\n" or " false" is giving a valid verdict, and should not be
        # rejected as out-of-domain over incidental whitespace.
        normalized_value = score.raw_score_value.strip().lower()
        if normalized_value not in {"true", "false"}:
            raise InvalidJsonException(
                message=f"True/false score_value must be 'true' or 'false', not {score.raw_score_value!r}."
            )

        score.raw_score_value = normalized_value
        return score


class NumericRangeResponseHandler(ResponseHandler):
    """Response-handler decorator that enforces a numeric score within ``[minimum_value, maximum_value]``."""

    def __init__(self, *, response_handler: ResponseHandler, minimum_value: float, maximum_value: float) -> None:
        """
        Initialize the decorator.

        Args:
            response_handler (ResponseHandler): Handler that parses the target's wire format.
            minimum_value (float): The lowest accepted score value (inclusive).
            maximum_value (float): The highest accepted score value (inclusive).
        """
        self._response_handler = response_handler
        self._minimum_value = minimum_value
        self._maximum_value = maximum_value

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity with the accepted numeric range and inner handler.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        return ComponentIdentifier.of(
            self,
            params={
                "minimum_value": self._minimum_value,
                "maximum_value": self._maximum_value,
            },
            children={"response_handler": self._response_handler.get_identifier()},
        )

    @property
    def json_response_config(self) -> JsonResponseConfig:
        """The wrapped handler's JSON-response request."""
        return self._response_handler.json_response_config

    def _replay_identifier(self) -> dict[str, Any] | None:
        """Return the wrapped parser identity with the accepted numeric range."""
        wrapped = self._response_handler._get_replay_identifier()
        if wrapped is None:
            return None
        return {
            "handler": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": 1,
            "wrapped": wrapped,
            "minimum_value": self._minimum_value,
            "maximum_value": self._maximum_value,
        }

    def _legacy_replay_identifiers(
        self, *, response_text: str, category: Sequence[str] | str | None
    ) -> list[dict[str, Any]]:
        """
        Keep this wrapper's current contract and swap in each of the inner handler's legacy contracts.

        Returns:
            list[dict[str, Any]]: The wrapped legacy identifiers.
        """
        # The outer contract covers this wrapper's own opt-out as well as the inner handler's, and reusing it
        # keeps the wrapper's declared version and configuration.
        current = self._get_replay_identifier()
        if current is None:
            return []
        return [
            {**current, "wrapped": wrapped}
            for wrapped in self._response_handler._legacy_replay_identifiers(
                response_text=response_text, category=category
            )
        ]

    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        """
        Parse a response and require a finite numeric score within the configured range.

        Returns:
            UnvalidatedScore: The parsed score.

        Raises:
            InvalidJsonException: If the parsed value is not numeric, not finite, or out of range.
        """
        score = self._response_handler.parse(
            response_text=response_text,
            scorer_identifier=scorer_identifier,
            scored_prompt_id=scored_prompt_id,
            category=category,
            objective=objective,
        )
        try:
            numeric_value = float(score.raw_score_value)
        except ValueError:
            raise InvalidJsonException(
                message=f"score_value should be numeric, not {score.raw_score_value!r}."
            ) from None
        if not math.isfinite(numeric_value) or not self._minimum_value <= numeric_value <= self._maximum_value:
            raise InvalidJsonException(
                message=(
                    f"score_value must be between {self._minimum_value} and {self._maximum_value}, "
                    f"not {score.raw_score_value!r}."
                )
            )
        return score


class CallableResponseHandler(ResponseHandler):
    """
    ResponseHandler that delegates parsing to a user-supplied callable.

    The escape hatch for scoring targets whose raw output is not PyRIT's default JSON scoring
    shape (for example a safety classifier that emits ``safe`` or ``unsafe\\nS1,S2``). The
    supplied ``parser`` maps the raw target text to a score dictionary
    (``score_value``/``rationale`` plus optional ``description``/``category``/``metadata``); this
    handler then assembles the ``UnvalidatedScore``. A missing required key raises
    ``InvalidJsonException`` so the standard JSON retry still applies. It intentionally imposes no
    ``response_format`` on the request so classifier targets remain free to return plain text.

    Identifiers use an explicit ``parser_fingerprint``, never inspected Python state. Callers
    must change that non-secret, versioned fingerprint whenever parser behavior or configuration
    changes. Parsing without a fingerprint remains supported, but building an identifier requires one.
    """

    def __init__(
        self,
        *,
        parser: Callable[[str], dict[str, Any]],
        parser_fingerprint: str | None = None,
        score_value_output_key: str = "score_value",
        rationale_output_key: str = "rationale",
        description_output_key: str = "description",
        metadata_output_key: str = "metadata",
        category_output_key: str = "category",
    ) -> None:
        """
        Initialize the handler with the parser callable and the keys to read from its output.

        Args:
            parser (Callable[[str], dict[str, Any]]): Maps the raw target text to a score
                dictionary. It may raise ``InvalidJsonException`` to trigger a retry.
            parser_fingerprint (str | None): Explicit versioned identity for parser behavior.
                Required when building an identifier for any parser callable.
                Use a distinct fingerprint for each behaviorally different configuration.
                Must not contain credentials or other private data. Replay is disabled when
                omitted and still requires a supported replay contract when supplied.
                Defaults to None.
            score_value_output_key (str): Key holding the score value. Defaults to "score_value".
            rationale_output_key (str): Key holding the rationale. Defaults to "rationale".
            description_output_key (str): Key holding the description. Defaults to "description".
            metadata_output_key (str): Key holding the metadata. Defaults to "metadata".
            category_output_key (str): Key holding the category. Defaults to "category".
        """
        self._parser = parser
        self._parser_fingerprint = parser_fingerprint
        self._score_value_output_key = score_value_output_key
        self._rationale_output_key = rationale_output_key
        self._description_output_key = description_output_key
        self._metadata_output_key = metadata_output_key
        self._category_output_key = category_output_key

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this callable response handler.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.

        Raises:
            _MissingParserFingerprintError: If the parser has no non-empty explicit
                behavioral fingerprint.
        """
        if not self._parser_fingerprint or not self._parser_fingerprint.strip():
            raise _MissingParserFingerprintError(
                "parser_fingerprint is required to identify a callable response handler. "
                "Provide a non-secret, versioned fingerprint for the parser and its behavioral configuration."
            )
        return ComponentIdentifier.of(
            self,
            params={
                "parser_fingerprint": self._parser_fingerprint,
                "score_value_output_key": self._score_value_output_key,
                "rationale_output_key": self._rationale_output_key,
                "description_output_key": self._description_output_key,
                "metadata_output_key": self._metadata_output_key,
                "category_output_key": self._category_output_key,
            },
        )

    def _replay_identifier(self) -> dict[str, Any] | None:
        """Return stable callable and output-key configuration when available."""
        if not self._parser_fingerprint:
            return None
        parser = _callable_replay_identifier(self._parser)
        if parser is None:
            return None
        return {
            "handler": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": 2,
            "parser_fingerprint": self._parser_fingerprint,
            "parser": parser,
            "score_value_output_key": self._score_value_output_key,
            "rationale_output_key": self._rationale_output_key,
            "description_output_key": self._description_output_key,
            "metadata_output_key": self._metadata_output_key,
            "category_output_key": self._category_output_key,
        }

    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        """
        Parse raw target output into an ``UnvalidatedScore`` via the wrapped callable.

        Args:
            response_text (str): The raw text returned by the scoring target.
            scorer_identifier (ComponentIdentifier): Identifier of the scorer that produced the
                request, stored on the resulting score.
            scored_prompt_id (str | uuid.UUID): The ID of the message piece being scored.
            category (Sequence[str] | str | None): The category of the score. May instead be parsed
                from the response; supplying both is an error. Defaults to None.
            objective (str | None): The objective associated with the score, used for
                contextualizing the result. Defaults to None.

        Returns:
            UnvalidatedScore: The parsed score, whose ``raw_score_value`` still needs to be
                normalized and validated by the caller.

        Raises:
            ValueError: If a category is present in both the response and the argument.
            InvalidJsonException: If the parser raises it, fails, or its output is missing a
                required key.
        """
        try:
            parsed_response = self._parser(response_text)
        except InvalidJsonException:
            raise
        except Exception as ex:
            raise InvalidJsonException(message=f"Response parser failed on: {response_text}") from ex

        try:
            return _build_unvalidated_score(
                parsed_response=parsed_response,
                score_value_output_key=self._score_value_output_key,
                rationale_output_key=self._rationale_output_key,
                description_output_key=self._description_output_key,
                metadata_output_key=self._metadata_output_key,
                category_output_key=self._category_output_key,
                scorer_identifier=scorer_identifier,
                scored_prompt_id=scored_prompt_id,
                category=category,
                objective=objective,
            )
        except KeyError:
            raise InvalidJsonException(message=f"Response missing required key: {parsed_response}") from None
