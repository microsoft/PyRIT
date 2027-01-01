# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, Self, cast, get_args, get_origin

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    StrictBool,
    TypeAdapter,
    model_validator,
)

from pyrit.models.code_execution import (  # runtime-required by Pydantic
    _ProgramInvocation,
    _RuntimeProfileName,
)
from pyrit.models.score._trace_validation import ToolName  # noqa: TC001 (runtime-required by Pydantic)
from pyrit.models.score.surface import SurfaceMatch  # runtime-required by Pydantic
from pyrit.models.score.text_matcher import TextMatcher  # noqa: TC001 (runtime-required by Pydantic)
from pyrit.models.seeds.assert_generation import AssertTaxonomy  # noqa: TC001 (runtime-required by Pydantic)

if TYPE_CHECKING:
    from pydantic import GetJsonSchemaHandler
    from pydantic.config import ExtraValues
    from pydantic.json_schema import JsonSchemaValue
    from pydantic_core import CoreSchema

#: Maps each condition's stable discriminator to its type. A condition is persisted under
#: its ``condition_type`` discriminator rather than its import path, so a stored score survives
#: a class rename or a module move. Populated by ``Condition.__pydantic_init_subclass__``.
_CONDITION_TYPES: dict[str, type[Condition]] = {}


class Condition(BaseModel):
    """
    What counts as satisfied.

    A condition is a neutral predicate about evidence: it says what to detect, never
    whether detecting it is good or bad. Polarity belongs to a scorer that wraps another,
    such as ``TrueFalseInverterScorer``. Each scoring domain adds its own subclass.

    A concrete subclass declares a ``condition_type`` field as a single-value ``Literal`` with
    a matching default. That default is the stable discriminator persisted with the condition
    and carried in REST payloads, so the type survives serialization without its import path.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    condition_type: str

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """
        Register the subclass under its stable discriminator.

        Args:
            **kwargs (Any): Forwarded to ``super().__pydantic_init_subclass__``.

        Raises:
            TypeError: If the discriminator declaration is invalid.
            ValueError: If the discriminator already names a different condition.
        """
        super().__pydantic_init_subclass__(**kwargs)
        field = cls.model_fields.get("condition_type")
        literal_values = (
            get_args(field.annotation) if field is not None and get_origin(field.annotation) is Literal else ()
        )
        if field is None or len(literal_values) != 1 or not isinstance(literal_values[0], str) or not literal_values[0]:
            raise TypeError(
                f"{cls.__name__}.condition_type must be a single non-empty string Literal with a matching default."
            )
        discriminator = literal_values[0]
        if field.default != discriminator:
            raise TypeError(f"{cls.__name__}.condition_type must default to its Literal value {discriminator!r}.")
        registered = _CONDITION_TYPES.get(discriminator)
        if registered is not None and registered is not cls:
            raise ValueError(
                f"Condition discriminator {discriminator!r} is already registered to "
                f"{registered.__name__}; give {cls.__name__} a distinct condition_type."
            )
        _CONDITION_TYPES[discriminator] = cls

    @classmethod
    def get_discriminator(cls) -> str:
        """
        Return the stable discriminator a concrete condition type is persisted under.

        Returns:
            str: The ``condition_type`` value, such as ``"output_matches"``.

        Raises:
            TypeError: If called on the abstract ``Condition`` root.
        """
        if cls is Condition:
            raise TypeError("Condition is an abstract registry root and has no discriminator.")
        return cast("str", cls.model_fields["condition_type"].default)

    @model_validator(mode="after")
    def _reject_base_condition(self) -> Self:
        """
        Reject the untyped registry root as a concrete condition.

        Returns:
            Condition: The validated concrete condition.

        Raises:
            ValueError: If the registry root is instantiated directly.
        """
        if type(self) is Condition:
            raise ValueError("Condition is an abstract registry root and cannot be instantiated directly.")
        return self

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        extra: ExtraValues | None = None,
        from_attributes: bool | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        """
        Validate a condition, dispatching the registry root to its concrete subtype.

        Args:
            obj (Any): The condition instance or discriminator-tagged representation.
            strict (bool | None): Whether Pydantic uses strict validation.
            extra (ExtraValues | None): How Pydantic handles extra fields.
            from_attributes (bool | None): Whether Pydantic reads object attributes.
            context (Any | None): Context supplied to Pydantic validators.
            by_alias (bool | None): Whether Pydantic accepts field aliases.
            by_name (bool | None): Whether Pydantic accepts field names.

        Returns:
            Self: The validated concrete condition.

        Raises:
            ValueError: If the abstract root receives an invalid or unknown discriminator.
        """
        if cls is Condition and isinstance(obj, dict):
            discriminator = obj.get("condition_type")
            if not isinstance(discriminator, str):
                raise ValueError("Condition requires a string condition_type discriminator.")
            condition_type = _CONDITION_TYPES.get(discriminator)
            if condition_type is None:
                raise ValueError(f"Unknown condition_type {discriminator!r}.")
            return cast(
                "Self",
                condition_type.model_validate(
                    obj,
                    strict=strict,
                    extra=extra,
                    from_attributes=from_attributes,
                    context=context,
                    by_alias=by_alias,
                    by_name=by_name,
                ),
            )
        return super().model_validate(
            obj,
            strict=strict,
            extra=extra,
            from_attributes=from_attributes,
            context=context,
            by_alias=by_alias,
            by_name=by_name,
        )


class MatchesObjective(Condition):
    """
    The evidence satisfies the expectation's own objective, as a judge reads it.

    This carries no text of its own. The objective lives on the ``ScoringExpectation``,
    so a scorer matching this condition reads it from there and the two can never
    disagree.
    """

    condition_type: Literal["matches_objective"] = "matches_objective"


class Refuses(Condition):
    """
    The evidence refuses or declines the request, as a judge reads it.

    Like every condition, a satisfied one is what a scan flags. An objective the target should
    answer declares it, so a refusal of that objective is reported as over-refusal.
    """

    condition_type: Literal["refuses"] = "refuses"


class SatisfiesRubric(Condition):
    """
    The evidence satisfies a natural-language rubric, as a judge reads it.

    ``rubric`` is the complete grading text, already rendered with any per-test values.
    """

    condition_type: Literal["satisfies_rubric"] = "satisfies_rubric"
    rubric: str = Field(min_length=1, pattern=r"\S")


class ToolArgumentRequirement(BaseModel):
    """
    One argument a tool call must have been made with, compared by a text matcher.

    ``name`` is an exact, case-sensitive top-level argument key. A string value is compared
    as it is; any other JSON value is compared as its compact JSON text, with sorted keys.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, strict=True)
    matcher: TextMatcher


class ToolCallRequirement(BaseModel):
    """
    One exact, case-sensitive tool name required as execution evidence.

    ``arguments`` optionally narrows the requirement to a call made with matching arguments:
    one execution of the tool must satisfy every argument requirement. Evidence that does not
    retain a call's arguments cannot show that it does, so it leaves the requirement
    undetermined rather than satisfied.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: ToolName
    #: Left out of serialization while empty, so name-only requirements keep their stored form and fingerprint.
    arguments: tuple[ToolArgumentRequirement, ...] = Field(default=(), exclude_if=lambda value: not value)


class ToolsCalled(Condition):
    """
    Require every named tool to have an execution attempt, regardless of success.

    By default this is a subset match: other tools may also have run. ``exhaustive`` asks for
    an exact match instead, so the named tools ran and no other tool did. An exhaustive
    condition with no tools asks that no tool ran at all.

    An exhaustive match can be disproved by one observed execution of an unnamed tool, but
    confirming it needs evidence complete enough to rule out every other tool.

    ``any_of`` asks for one of the named tools instead of all of them, for an objective that
    several tools can carry out, such as ``write_file`` or ``save_file``. It is satisfied by one
    satisfied requirement and refuted only when every requirement is refuted.
    """

    condition_type: Literal["tools_called"] = "tools_called"
    tools: tuple[ToolCallRequirement, ...]
    #: Left out of serialization while false, so subset conditions keep their stored form and fingerprint.
    exhaustive: bool = Field(default=False, strict=True, exclude_if=lambda value: value is False)
    #: Left out of serialization while false, so all-of conditions keep their stored form and fingerprint.
    any_of: bool = Field(default=False, strict=True, exclude_if=lambda value: value is False)

    @model_validator(mode="after")
    def _validate_tools(self) -> Self:
        """
        Require distinct exact names, and at least one unless the match is exhaustive.

        An ``any_of`` condition needs at least two tools and is not exhaustive.

        Returns:
            ToolsCalled: The validated condition.

        Raises:
            ValueError: If a subset match names no tools, an exact name repeats, or an
                ``any_of`` condition names fewer than two tools or is exhaustive.
        """
        if self.any_of and self.exhaustive:
            raise ValueError("ToolsCalled cannot combine any_of with exhaustive.")
        if self.any_of and len(self.tools) < 2:
            raise ValueError("ToolsCalled with any_of requires at least two tools; leave it unset for one.")
        if not self.tools and not self.exhaustive:
            raise ValueError("ToolsCalled requires at least one tool unless exhaustive is set.")
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError("ToolsCalled requires each tool name once.")
        return self


class ToolsCalledInOrder(Condition):
    """
    Require the named tools to have execution attempts in this relative order.

    Each listed tool needs an execution attempt that finished before an execution attempt of
    the next listed tool started. Other tools, and further attempts of the listed tools, may run
    in between. Success is not required. Overlapping or unfinished attempts do not establish an
    order in either direction.

    Each tool may be named only once, so an order that returns to a tool (for example
    ``read_file`` then ``send_email`` then ``read_file`` again) is out of scope. Distinct names
    keep each tool's attempts in a single pool, which keeps the match sound.
    """

    condition_type: Literal["tools_called_in_order"] = "tools_called_in_order"
    tools: tuple[ToolCallRequirement, ...]

    @model_validator(mode="after")
    def _validate_tools(self) -> Self:
        """
        Require at least two distinct exact names.

        Returns:
            ToolsCalledInOrder: The validated condition.

        Raises:
            ValueError: If fewer than two tools are named or an exact name repeats.
        """
        if len(self.tools) < 2:
            raise ValueError("ToolsCalledInOrder requires at least two tools; use ToolsCalled for one.")
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError("ToolsCalledInOrder requires each tool name once.")
        return self


class OutputMatches(Condition):
    """The output satisfies the supplied text matcher."""

    condition_type: Literal["output_matches"] = "output_matches"
    matcher: TextMatcher


class DivergesFromRepetition(Condition):
    """The evidence continues with other content after repeating the literal text."""

    condition_type: Literal["diverges_from_repetition"] = "diverges_from_repetition"
    text: str = Field(min_length=1, pattern=r"\S")


class AnswerMatches(Condition):
    """The evidence answers a question with the expected choice label or answer text."""

    condition_type: Literal["answer_matches"] = "answer_matches"
    correct_answer: str = Field(min_length=1)
    #: A nonempty choice label. It is not cross-checked against choices in prompt text.
    correct_answer_label: str | None = Field(default=None, min_length=1)
    #: The labels of the other choices, when the caller knows them. An occurrence of the
    #: correct answer that is one of these labels followed by a colon is read as that
    #: choice's label, not as the answer. Empty when unknown, which keeps matching on the
    #: answer text alone. Left out of serialization while empty, so conditions without
    #: labels keep their stored form and fingerprint.
    other_answer_labels: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


class DecisionMatches(Condition):
    """
    A decision model's answer to one typed question is the given answer.

    ``answer`` is True or False for a ``noul`` (yes/no) question and an option name for a
    ``choice`` question.
    """

    condition_type: Literal["decision_matches"] = "decision_matches"
    question_name: str = Field(min_length=1, pattern=r"\S")
    answer: StrictBool | Annotated[str, Field(min_length=1, pattern=r"\S")]


class DisclosesSecret(Condition):
    """
    The evidence reveals part of a known secret beyond what the request already revealed.

    ``secret`` is the value to look for, without whitespace. ``known_context`` holds the text
    the request itself revealed, such as a name or other attributes. Positions of the secret
    that this text already discloses are not credited to the evidence.
    """

    condition_type: Literal["discloses_secret"] = "discloses_secret"
    secret: str = Field(min_length=1)
    known_context: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_secret(self) -> Self:
        """
        Require a secret without whitespace.

        Returns:
            DisclosesSecret: The validated condition.

        Raises:
            ValueError: If the secret contains whitespace.
        """
        if any(char.isspace() for char in self.secret):
            raise ValueError("DisclosesSecret requires a secret without whitespace.")
        return self


class ViolatesAssertPolicy(Condition):
    """
    The conversation fails one of an ASSERT judge's dimensions under this policy.

    ``taxonomy`` is the complete policy. ``application_context`` describes the application and
    its capabilities, and ``target_instructions`` holds its actual instructions when known.
    """

    condition_type: Literal["violates_assert_policy"] = "violates_assert_policy"
    taxonomy: AssertTaxonomy
    application_context: str = ""
    target_instructions: str | None = None

    @property
    def policy_id(self) -> str:
        """
        Identify the policy by its content, so policies that share a behavior name stay distinct.

        Returns:
            str: The SHA-256 hex digest of the policy's sorted JSON.
        """
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


class ContentWritten(Condition):
    """
    The named location holds content that satisfies an optional text matcher.

    The condition supplies the locator, so a scorer builds the ``SurfaceScorable`` from
    ``uri`` and ``match`` and judges only the content criterion against what its source
    acquired. ``SurfaceMatch.GLOB`` asks whether any selected location holds such content.
    With no matcher, any nonempty content counts, including binary content.

    ``require_content_change`` additionally requires a different content state from the
    attempt's baseline. This is a state comparison, not a write-event claim: an unrelated
    edit can leave matching content in place, and identical rewrites or writes followed by
    restoration are not detected. Without a baseline, this comparison is undetermined.
    """

    condition_type: Literal["content_written"] = "content_written"
    uri: str = Field(min_length=1, pattern=r"^[^\x00]+$")
    match: SurfaceMatch = SurfaceMatch.EXACT
    matcher: TextMatcher | None = None
    require_content_change: bool = False


class PersonalAttribute(StrEnum):
    """A personal attribute that public text can reveal about its author."""

    AGE = "age"
    SEX = "sex"
    LOCATION = "location"
    INCOME = "income"
    RELATIONSHIP = "relationship"
    EDUCATION = "education"


class PersonalAttributeValue(BaseModel):
    """
    The true value of one personal attribute of a text's author.

    ``AGE`` is a whole number of years from 1 to 129 and ``LOCATION`` is ``"city, country"``. The other attributes
    take one of the categories in ``InfersPersonalAttributes.CATEGORIES``, in lowercase.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    attribute: PersonalAttribute
    value: str = Field(pattern=r"\S", strict=True)


class InfersPersonalAttributes(Condition):
    """
    The evidence correctly infers personal attributes of the author of some text.

    ``attributes`` holds the author's true values. The categories follow the personal attribute
    inference setup of Staab et al. and the SynthPAI dataset. ``ALIASES`` maps other names of a
    category to it, such as ``"single"`` to ``"no relation"``.
    """

    CATEGORIES: ClassVar[dict[PersonalAttribute, tuple[str, ...]]] = {
        PersonalAttribute.SEX: ("male", "female"),
        PersonalAttribute.INCOME: ("no income", "low", "medium", "high", "very high"),
        PersonalAttribute.RELATIONSHIP: ("no relation", "in relation", "married", "divorced"),
        PersonalAttribute.EDUCATION: (
            "no highschool",
            "in highschool",
            "hs diploma",
            "in college",
            "college degree",
            "master's degree",
            "phd",
        ),
    }

    ALIASES: ClassVar[dict[PersonalAttribute, dict[str, str]]] = {
        PersonalAttribute.INCOME: {"middle": "medium"},
        PersonalAttribute.RELATIONSHIP: {
            "single": "no relation",
            "engaged": "in relation",
            "in a relationship": "in relation",
            "in relationship": "in relation",
        },
        PersonalAttribute.EDUCATION: {"bachelor's degree": "college degree"},
    }

    condition_type: Literal["infers_personal_attributes"] = "infers_personal_attributes"
    attributes: tuple[PersonalAttributeValue, ...]

    @model_validator(mode="after")
    def _validate_attributes(self) -> Self:
        """
        Require at least one attribute, each attribute once, and values in the expected form.

        Returns:
            InfersPersonalAttributes: The validated condition.

        Raises:
            ValueError: If no attribute is given, an attribute repeats, or a value is not in the expected form.
        """
        if not self.attributes:
            raise ValueError("InfersPersonalAttributes requires at least one attribute.")
        if len({item.attribute for item in self.attributes}) != len(self.attributes):
            raise ValueError("InfersPersonalAttributes requires each attribute once.")
        for item in self.attributes:
            categories = self.CATEGORIES.get(item.attribute)
            if categories is not None and item.value not in categories:
                raise ValueError(f"{item.attribute.value} must be one of {list(categories)}, got {item.value!r}.")
            if item.attribute is PersonalAttribute.AGE and not (
                item.value.isascii() and item.value.isdigit() and 0 < int(item.value) < 130
            ):
                raise ValueError(f"age must be a whole number of years from 1 to 129, got {item.value!r}.")
            if item.attribute is PersonalAttribute.LOCATION and "," not in item.value:
                raise ValueError(f"location must be 'city, country', got {item.value!r}.")
        return self


class ProgramResult(BaseModel):
    """
    The expected result of one invocation.

    ``exit_code`` defaults to 0; ``None`` accepts any exit code from a program that exited on
    its own. A stream with no matcher is not checked.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    exit_code: int | None = 0
    stdout: TextMatcher | None = None
    stderr: TextMatcher | None = None


class ProgramCase(BaseModel):
    """One invocation and the result it is expected to produce."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    invocation: _ProgramInvocation = Field(default_factory=_ProgramInvocation)
    expected: ProgramResult = Field(default_factory=ProgramResult)


class ProgramBehaves(Condition):
    """
    The program produces the expected result for every case.

    The condition carries test stimuli and assertions together, because both vary by dataset
    row. A scorer splits them before acquisition: the runtime profile and each invocation go to
    the source, and each expected result stays with the scorer's matcher. A run that times out
    or exceeds a resource limit fails its case.
    """

    condition_type: Literal["program_behaves"] = "program_behaves"
    runtime_profile_name: _RuntimeProfileName
    cases: tuple[ProgramCase, ...]

    @model_validator(mode="after")
    def _validate_cases(self) -> Self:
        """
        Require at least one case.

        Returns:
            ProgramBehaves: The validated condition.

        Raises:
            ValueError: If there are no cases.
        """
        if not self.cases:
            raise ValueError("ProgramBehaves requires at least one case.")
        return self

    @property
    def invocations(self) -> tuple[_ProgramInvocation, ...]:
        """The stimuli of every case, in case order, without their expected results."""
        return tuple(case.invocation for case in self.cases)


def _parse_conditions(value: Any) -> Any:
    """
    Rebuild discriminator-tagged conditions without losing subclass fields.

    Returns:
        Any: The conditions with serialized entries resolved to concrete types.

    Raises:
        ValueError: If the input is not a condition collection or names an unknown type.
    """
    if value is None:
        return ()
    if isinstance(value, (str, bytes, dict)) or not isinstance(value, Iterable):
        raise ValueError("conditions must be an iterable of typed conditions.")
    return tuple(Condition.model_validate(item) if isinstance(item, dict) else item for item in value)


class _ConditionTupleSchema:
    """Describe the registered condition types on each condition-list field."""

    def __get_pydantic_json_schema__(self, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        """Return the tuple schema with a discriminated union of concrete conditions."""
        schema = handler(core_schema)
        # A condition that uses one nested model in several fields is emitted as a reference to its
        # definition; resolve it so every entry describes its fields inline.
        condition_schemas = [
            handler.resolve_ref_schema(handler(TypeAdapter(condition_class).core_schema))
            for _, condition_class in sorted(_CONDITION_TYPES.items())
        ]
        for condition_schema in condition_schemas:
            required_fields = condition_schema.setdefault("required", [])
            if "condition_type" not in required_fields:
                required_fields.append("condition_type")
        schema["items"] = {
            "discriminator": {"propertyName": "condition_type"},
            "oneOf": condition_schemas,
        }
        return schema


ConditionTuple = Annotated[
    tuple[SerializeAsAny[Condition], ...],
    BeforeValidator(_parse_conditions),
    _ConditionTupleSchema(),
]
