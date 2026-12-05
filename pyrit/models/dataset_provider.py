# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyrit.common import print_deprecation_message
from pyrit.models.dataset_license import DatasetLicense

# TODO(PyRIT 1.5): Remove DatasetProviderInfo.license_url.
_LICENSE_URL_REMOVED_IN = "1.5.0"


class DatasetPaper(BaseModel):
    """The paper that introduces a dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str = Field(..., min_length=1, description="Where to read the paper, such as its arXiv page")
    title: str | None = Field(None, description="The paper's title")


class DatasetProviderInfo(BaseModel):
    """Facts and coarse estimates for a dataset provider's default configuration."""

    description: str | None = None
    source_url: str | None = None
    license: DatasetLicense | None = Field(None, description="The license the source states; None when not declared")
    paper: DatasetPaper | None = Field(None, description="The paper that introduces the dataset")
    access_url: str | None = None
    required_environment_variables: tuple[str, ...] = ()
    modalities: list[str] = Field(default_factory=list)
    harm_categories: list[str] = Field(default_factory=list)
    size: list[str] = Field(default_factory=list)
    load_time: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _move_license_url(cls, data: Any) -> Any:
        """
        Turn the deprecated ``license_url`` argument into a license known only by its link.

        Returns:
            Any: The input, with ``license_url`` moved into ``license``.
        """
        if not isinstance(data, dict) or "license_url" not in data:
            return data
        print_deprecation_message(
            old_item=f"{cls.__name__}(license_url=...)",
            new_item=f"{cls.__name__}(license=DatasetLicense(...))",
            removed_in=_LICENSE_URL_REMOVED_IN,
        )
        data = dict(data)
        url = data.pop("license_url")
        if url is not None and data.get("license") is None:
            data["license"] = DatasetLicense(name="License", url=url)
        return data

    @property
    def license_url(self) -> str | None:
        """The link to the license. Deprecated: read ``license.url``."""
        print_deprecation_message(
            old_item=f"{type(self).__name__}.license_url",
            new_item=f"{type(self).__name__}.license.url",
            removed_in=_LICENSE_URL_REMOVED_IN,
        )
        return self.license.url if self.license else None
