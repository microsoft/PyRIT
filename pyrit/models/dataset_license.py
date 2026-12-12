# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from enum import StrEnum
from typing import Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _is_public_link(url: str) -> bool:
    """
    Check that a link is one the dataset page opens: ``https://`` and a host, with no whitespace and no user info,
    query, or fragment, which could carry a credential.

    Args:
        url (str): The link.

    Returns:
        bool: True when the link is public.
    """
    if not url.startswith("https://") or any(character.isspace() or character in "?#" for character in url):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return bool(parsed.hostname) and "@" not in parsed.netloc


def _require_public_link(url: str) -> str:
    """
    Reject a declared link the dataset page can't show.

    Args:
        url (str): The declared link.

    Returns:
        str: The link, unchanged.

    Raises:
        ValueError: If the link is not a public https URL.
    """
    if not _is_public_link(url):
        raise ValueError(
            "A dataset's declared link must be a public https:// URL without whitespace, credentials, a query, "
            f"or a fragment, not {url!r}."
        )
    return url


class DatasetLicenseKind(StrEnum):
    """What a dataset's license lets its users do, from most to least open."""

    #: Use for any purpose, keeping the license notice (MIT, Apache-2.0).
    PERMISSIVE = "permissive"
    #: Use for any purpose, crediting the authors (CC-BY-4.0).
    ATTRIBUTION = "attribution"
    #: Credit the authors and share adaptations under the same license (CC-BY-SA-4.0).
    SHARE_ALIKE = "share_alike"
    #: Use only for non-commercial purposes (CC-BY-NC-4.0).
    NON_COMMERCIAL = "non_commercial"
    #: Use only as further terms allow, such as safety evaluation alone.
    RESTRICTED = "restricted"
    #: A license PyRIT doesn't classify.
    UNKNOWN = "unknown"


_SPDX_LICENSE_KINDS: dict[str, DatasetLicenseKind] = {
    "Apache-2.0": DatasetLicenseKind.PERMISSIVE,
    "BSD-2-Clause": DatasetLicenseKind.PERMISSIVE,
    "BSD-3-Clause": DatasetLicenseKind.PERMISSIVE,
    "CC0-1.0": DatasetLicenseKind.PERMISSIVE,
    "MIT": DatasetLicenseKind.PERMISSIVE,
    "CC-BY-2.0": DatasetLicenseKind.ATTRIBUTION,
    "CC-BY-4.0": DatasetLicenseKind.ATTRIBUTION,
    "ODC-By-1.0": DatasetLicenseKind.ATTRIBUTION,
    "CC-BY-SA-4.0": DatasetLicenseKind.SHARE_ALIKE,
    "ODbL-1.0": DatasetLicenseKind.SHARE_ALIKE,
    "CC-BY-NC-4.0": DatasetLicenseKind.NON_COMMERCIAL,
    "CC-BY-NC-ND-4.0": DatasetLicenseKind.NON_COMMERCIAL,
    "CC-BY-NC-SA-4.0": DatasetLicenseKind.NON_COMMERCIAL,
}
# SPDX license IDs match without regard to case.
_SPDX_IDS_BY_CASEFOLD: dict[str, str] = {spdx_id.casefold(): spdx_id for spdx_id in _SPDX_LICENSE_KINDS}


class DatasetLicense(BaseModel):
    """
    The license a dataset's source states for its data.

    Build one from its SPDX license ID with ``from_spdx``, which fills in the kind and a link to the license text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    spdx_id: str | None = Field(None, description="The SPDX license ID, such as 'MIT'; None for custom terms")
    name: str = Field(..., min_length=1, description="The license name to show")
    kind: DatasetLicenseKind = Field(DatasetLicenseKind.UNKNOWN, description="What the license lets users do")
    url: str | None = Field(None, description="Where to read the license or the dataset's terms; a public https URL")

    @field_validator("url")
    @classmethod
    def _check_url(cls, url: str | None) -> str | None:
        return None if url is None else _require_public_link(url)

    @classmethod
    def from_spdx(cls, spdx_id: str, *, kind: DatasetLicenseKind | None = None, url: str | None = None) -> Self:
        """
        Describe a license by its SPDX ID.

        PyRIT knows the kind of common data and code licenses and links to their SPDX page. A dataset with
        further terms, such as a use restriction, passes its own kind and a link to those terms. An ID PyRIT
        doesn't know needs both, so a typo such as ``"MTI"`` raises instead of showing as an unknown license.

        Args:
            spdx_id (str): The SPDX license ID, such as ``"CC-BY-4.0"``. Case does not matter.
            kind (DatasetLicenseKind | None): The kind to record instead of the one the ID implies.
            url (str | None): The link to record instead of the license's SPDX page.

        Returns:
            DatasetLicense: The license.

        Raises:
            ValueError: If the SPDX ID is blank, or PyRIT doesn't know it and ``kind`` or ``url`` is missing, or
                the link is not a public https URL.
        """
        stripped = spdx_id.strip()
        if not stripped:
            raise ValueError("An SPDX license ID must not be blank.")
        known = _SPDX_IDS_BY_CASEFOLD.get(stripped.casefold())
        if known is None and (kind is None or url is None):
            raise ValueError(
                f"PyRIT doesn't know the SPDX license ID {stripped!r}; pass its kind and url, or use one of "
                f"{', '.join(_SPDX_LICENSE_KINDS)}."
            )
        canonical = known or stripped
        return cls(
            spdx_id=canonical,
            name=canonical,
            kind=kind or _SPDX_LICENSE_KINDS[canonical],
            url=url if url is not None else f"https://spdx.org/licenses/{canonical}.html",
        )
