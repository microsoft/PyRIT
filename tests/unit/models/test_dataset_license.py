# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit.models import DatasetLicense, DatasetLicenseKind, DatasetPaper, DatasetProviderInfo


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


def test_from_spdx_leaves_an_unknown_id_unclassified_and_unlinked() -> None:
    declared = DatasetLicense.from_spdx("LicenseRef-Custom")

    assert declared == DatasetLicense(spdx_id="LicenseRef-Custom", name="LicenseRef-Custom")
    assert (declared.kind, declared.url) == (DatasetLicenseKind.UNKNOWN, None)


def test_from_spdx_rejects_a_blank_id() -> None:
    with pytest.raises(ValueError, match="must not be blank"):
        DatasetLicense.from_spdx("  ")


def test_license_and_paper_are_frozen_and_reject_unknown_fields() -> None:
    declared = DatasetLicense.from_spdx("MIT")
    with pytest.raises(ValidationError):
        declared.name = "Other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        DatasetPaper(url="https://example.com/paper", authors=["A"])  # type: ignore[call-arg]


def test_provider_info_moves_a_deprecated_license_url_into_a_license() -> None:
    with pytest.warns(DeprecationWarning, match="license_url"):
        info = DatasetProviderInfo(license_url="https://example.com/license")  # type: ignore[call-arg]

    assert info.license == DatasetLicense(name="License", url="https://example.com/license")
    with pytest.warns(DeprecationWarning, match="license_url"):
        assert info.license_url == "https://example.com/license"
    assert "license_url" not in info.model_dump()


def test_provider_info_keeps_a_declared_license_over_a_deprecated_license_url() -> None:
    declared = DatasetLicense.from_spdx("MIT")

    with pytest.warns(DeprecationWarning):
        info = DatasetProviderInfo(license=declared, license_url="https://example.com/other")  # type: ignore[call-arg]

    assert info.license == declared
