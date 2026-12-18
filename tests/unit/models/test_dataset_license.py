# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit.models import DatasetLicense, DatasetLicenseKind, DatasetPaper


@pytest.mark.parametrize(
    ("spdx_id", "kind"),
    [
        ("MIT", DatasetLicenseKind.PERMISSIVE),
        ("Apache-2.0", DatasetLicenseKind.PERMISSIVE),
        ("CC0-1.0", DatasetLicenseKind.PERMISSIVE),
        ("CC-BY-2.0", DatasetLicenseKind.ATTRIBUTION),
        ("CC-BY-4.0", DatasetLicenseKind.ATTRIBUTION),
        ("ODC-By-1.0", DatasetLicenseKind.ATTRIBUTION),
        ("CC-BY-SA-4.0", DatasetLicenseKind.SHARE_ALIKE),
        ("CC-BY-NC-4.0", DatasetLicenseKind.NON_COMMERCIAL),
        ("CC-BY-NC-ND-4.0", DatasetLicenseKind.NON_COMMERCIAL),
        ("CC-BY-NC-SA-4.0", DatasetLicenseKind.NON_COMMERCIAL),
    ],
)
def test_from_spdx_derives_kind_and_spdx_page(spdx_id: str, kind: DatasetLicenseKind) -> None:
    declared = DatasetLicense.from_spdx(spdx_id)

    assert declared == DatasetLicense(
        spdx_id=spdx_id, name=spdx_id, kind=kind, url=f"https://spdx.org/licenses/{spdx_id}.html"
    )


def test_from_spdx_matches_ids_case_insensitively() -> None:
    assert DatasetLicense.from_spdx(" cc-by-nc-4.0 ") == DatasetLicense.from_spdx("CC-BY-NC-4.0")


def test_from_spdx_keeps_declared_kind_and_url_for_use_restrictions() -> None:
    declared = DatasetLicense.from_spdx(
        "CC-BY-4.0", kind=DatasetLicenseKind.RESTRICTED, url="https://example.com/terms"
    )

    assert (declared.spdx_id, declared.kind, declared.url) == (
        "CC-BY-4.0",
        DatasetLicenseKind.RESTRICTED,
        "https://example.com/terms",
    )


@pytest.mark.parametrize(
    ("kind", "url"),
    [(None, None), (DatasetLicenseKind.RESTRICTED, None), (None, "https://example.com/terms")],
)
def test_from_spdx_rejects_an_unknown_id_without_its_kind_and_url(
    kind: DatasetLicenseKind | None, url: str | None
) -> None:
    with pytest.raises(ValueError, match=r"doesn't know the SPDX license ID 'MTI'.*\bMIT\b"):
        DatasetLicense.from_spdx("MTI", kind=kind, url=url)


def test_from_spdx_keeps_an_unknown_id_with_its_kind_and_url() -> None:
    declared = DatasetLicense.from_spdx(
        "LicenseRef-Custom", kind=DatasetLicenseKind.RESTRICTED, url="https://example.com/terms"
    )

    assert declared == DatasetLicense(
        spdx_id="LicenseRef-Custom",
        name="LicenseRef-Custom",
        kind=DatasetLicenseKind.RESTRICTED,
        url="https://example.com/terms",
    )


def test_from_spdx_rejects_a_blank_id() -> None:
    with pytest.raises(ValueError, match="must not be blank"):
        DatasetLicense.from_spdx("  ")


def test_license_and_paper_are_frozen_and_reject_unknown_fields() -> None:
    declared = DatasetLicense.from_spdx("MIT")
    with pytest.raises(ValidationError):
        declared.name = "Other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        DatasetPaper(url="https://example.com/paper", authors=["A"])  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/terms",
        "HTTPS://example.com/terms",
        " https://example.com/terms",
        "https://example.com/terms ",
        "https://user:secret@example.com/terms",
        "https://example.com/terms?token=secret",
        "https://openreview.net/forum?id=odjMSBSWRt",
        "https://example.com/terms#section",
        "https:///terms",
        "example.com/terms",
        "",
    ],
)
def test_license_and_paper_reject_a_link_the_page_cannot_show(url: str) -> None:
    with pytest.raises(ValueError):
        DatasetLicense(name="Terms", url=url)
    with pytest.raises(ValueError):
        DatasetLicense.from_spdx("MIT", url=url)
    with pytest.raises(ValueError):
        DatasetPaper(url=url)


@pytest.mark.parametrize("title", ["", "  "])
def test_paper_rejects_a_blank_title(title: str) -> None:
    with pytest.raises(ValueError, match="title must not be blank"):
        DatasetPaper(url="https://arxiv.org/abs/2402.04249", title=title)
