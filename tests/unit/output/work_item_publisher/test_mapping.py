# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.models import DEFAULT_FINDING_FIELDS, FindingField, FindingFields
from pyrit.output import WorkItemField, WorkItemFieldKind, WorkItemFieldMap

FIELDS = FindingFields(
    severity=FindingField(
        key="severity",
        label="Severity",
        type="choice",
        options={("high", "High"): [("remote", "Remote")], ("low", "Low"): []},
        levels=[("severity_reason", "Reason")],
    ),
    fields=[
        FindingField(key="harm_type", label="Harm type", type="choice", options=[("hate", "Hate")], allow_other=True),
        FindingField(key="description", label="Description", type="multiline"),
        FindingField(key="build", label="Build", type="text"),
        FindingField(key="cvss", label="CVSS", type="number"),
    ],
)
BODY = WorkItemField("body", WorkItemFieldKind.RICH_TEXT)
EVERY_KEY = {
    "severity": WorkItemField("Severity", WorkItemFieldKind.CHOICE),
    "severity_reason": WorkItemField("Reason", WorkItemFieldKind.CHOICE),
    "harm_type": WorkItemField("Harm", WorkItemFieldKind.TEXT),
    "description": WorkItemField("Description", WorkItemFieldKind.RICH_TEXT),
    "build": WorkItemField("Build", WorkItemFieldKind.TEXT),
    "cvss": WorkItemField("Score", WorkItemFieldKind.TEXT),
}


def test_a_map_that_covers_every_field_and_level_has_no_errors() -> None:
    assert WorkItemFieldMap(fields=EVERY_KEY, body=BODY).coverage_errors(FIELDS) == []


def test_fields_neither_mapped_nor_unmapped_go_into_the_body() -> None:
    field_map = WorkItemFieldMap(fields={"severity": EVERY_KEY["severity"]}, body=BODY)

    assert field_map.coverage_errors(FIELDS) == []
    assert field_map.body_omit == {"severity"}


def test_the_body_leaves_out_mapped_and_unmapped_keys() -> None:
    field_map = WorkItemFieldMap(fields={"build": EVERY_KEY["build"]}, body=BODY, unmapped_keys=["cvss"])

    assert field_map.body_omit == {"build", "cvss"}


def test_keys_mapped_twice_or_unknown_are_errors() -> None:
    field_map = WorkItemFieldMap(
        fields={**EVERY_KEY, "retired": WorkItemField("Old", WorkItemFieldKind.TEXT)},
        body=BODY,
        unmapped_keys={"build", "typo"},
    )

    assert field_map.coverage_errors(FIELDS) == [
        "'build' is both mapped and in unmapped_keys.",
        "'retired' in the field map isn't a finding field or level.",
        "'typo' in the field map isn't a finding field or level.",
    ]


@pytest.mark.parametrize(
    ("key", "kind", "error"),
    [
        (
            "harm_type",
            WorkItemFieldKind.CHOICE,
            "'harm_type' takes Other text, so it can't go to choice field 'Target'",
        ),
        ("build", WorkItemFieldKind.CHOICE, "'build' is a text field, so it can't go to choice field 'Target'"),
        ("cvss", WorkItemFieldKind.CHOICE, "'cvss' is a number field, so it can't go to choice field 'Target'"),
        ("description", WorkItemFieldKind.CHOICE, "'description' is a multiline field, so it can't go to choice field"),
        (
            "description",
            WorkItemFieldKind.TEXT,
            "'description' is a multiline field, so it can't go to text field 'Target'",
        ),
        ("severity", WorkItemFieldKind.TEXT, None),
        ("severity_reason", WorkItemFieldKind.RICH_TEXT, None),
        ("harm_type", WorkItemFieldKind.TEXT, None),
        ("harm_type", WorkItemFieldKind.RICH_TEXT, None),
        ("build", WorkItemFieldKind.RICH_TEXT, None),
    ],
)
def test_each_mapped_key_must_fit_its_kind(key: str, kind: WorkItemFieldKind, error: str | None) -> None:
    field_map = WorkItemFieldMap(fields={**EVERY_KEY, key: WorkItemField("Target", kind)}, body=BODY)

    errors = field_map.coverage_errors(FIELDS)

    if error is None:
        assert errors == []
    else:
        [message] = errors
        assert message.startswith(error)


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        (
            WorkItemFieldKind.CHOICE,
            (
                "'description' is a multiline field, so it can't go to choice field 'Description'; map it to a text "
                "or rich_text field or leave it to the body."
            ),
        ),
        (
            WorkItemFieldKind.TEXT,
            (
                "'description' is a multiline field, so it can't go to text field 'Description'; map it to a "
                "rich_text field or leave it to the body."
            ),
        ),
    ],
)
def test_a_kind_error_suggests_the_body(kind: WorkItemFieldKind, message: str) -> None:
    field_map = WorkItemFieldMap(fields={"description": WorkItemField("Description", kind)}, body=BODY)

    assert field_map.coverage_errors(FIELDS) == [message]


def test_default_severity_and_harm_type_are_publishable() -> None:
    field_map = WorkItemFieldMap(
        fields={
            "severity": WorkItemField("Severity", WorkItemFieldKind.TEXT),
            "harm_type": WorkItemField("Harm", WorkItemFieldKind.RICH_TEXT),
            "description": WorkItemField("Description", WorkItemFieldKind.RICH_TEXT),
        },
        body=BODY,
    )

    assert field_map.coverage_errors(DEFAULT_FINDING_FIELDS) == []


def test_a_new_field_without_a_map_change_goes_into_the_body_not_dropped() -> None:
    field_map = WorkItemFieldMap(fields=EVERY_KEY, body=BODY)
    fields = FIELDS.model_copy(
        update={"fields": [*FIELDS.fields, FindingField(key="impact", label="Impact", type="text")]}
    )

    assert field_map.coverage_errors(fields) == []
    assert "impact" not in field_map.body_omit


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"fields": {}}, TypeError, "body"),
        (
            {"fields": {}, "body": WorkItemField("body", WorkItemFieldKind.TEXT)},
            ValueError,
            "must be a rich_text field",
        ),
        (
            {"fields": {"build": WorkItemField("body", WorkItemFieldKind.TEXT)}, "body": BODY},
            ValueError,
            "'build' maps to 'body', which is the body.",
        ),
        ({"fields": {}, "body": BODY, "unmapped_keys": "build"}, TypeError, "not one string"),
    ],
    ids=["no body", "plain text body", "key mapped to the body", "one string"],
)
def test_the_map_rejects_an_invalid_shape(arguments: dict[str, object], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        WorkItemFieldMap(**arguments)  # type: ignore[arg-type]


def test_a_work_item_field_needs_a_name_and_a_kind() -> None:
    assert WorkItemField("Custom.Severity", "choice").kind is WorkItemFieldKind.CHOICE  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs a name"):
        WorkItemField(" ", WorkItemFieldKind.TEXT)
    with pytest.raises(ValueError):
        WorkItemField("Custom.Severity", "html")  # type: ignore[arg-type]


def test_the_map_is_frozen_and_records_its_identity() -> None:
    source = {"build": EVERY_KEY["build"]}
    field_map = WorkItemFieldMap(fields=source, body=BODY, unmapped_keys=["cvss", "description"])
    source["cvss"] = EVERY_KEY["cvss"]

    assert dict(field_map.fields) == {"build": EVERY_KEY["build"]}
    with pytest.raises(TypeError):
        field_map.fields["cvss"] = EVERY_KEY["cvss"]  # type: ignore[index]
    assert field_map.identifier_params == {
        "fields": {"build": {"name": "Build", "kind": "text"}},
        "body": {"name": "body", "kind": "rich_text"},
        "unmapped_keys": ["cvss", "description"],
    }
