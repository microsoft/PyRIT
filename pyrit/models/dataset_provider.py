# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pyrit.models.dataset_license import DatasetLicense, _require_public_link


class DatasetPaper(BaseModel):
    """The paper that introduces a dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str = Field(
        ..., min_length=1, description="Where to read the paper, such as its arXiv page; a public https URL"
    )
    title: str | None = Field(None, description="The paper's title")

    @field_validator("url")
    @classmethod
    def _check_url(cls, url: str) -> str:
        return _require_public_link(url)

    @field_validator("title")
    @classmethod
    def _check_title(cls, title: str | None) -> str | None:
        if title is not None and not title.strip():
            raise ValueError("A paper's title must not be blank; leave it unset instead.")
        return title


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
