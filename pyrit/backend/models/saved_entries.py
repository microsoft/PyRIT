# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Request and response models for a saved registry entry's file."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer

from pyrit.models.catalog import ComponentRecipe, RegistryRecipeKind, RestoreFailureReason, TechniqueRecipe


class SavedEntryResponse(BaseModel):
    """A saved target, converter, scorer, or technique, as its file describes it."""

    kind: RegistryRecipeKind = Field(..., description="The kind of entry: targets, converters, scorers, or techniques")
    name: str = Field(..., description="The entry's name")
    version: str | None = Field(
        None,
        description=(
            "The file's version, to send back as expected_version when changing it; null when the file can't be read"
        ),
    )
    problem: RestoreFailureReason | None = Field(
        None,
        description=(
            "Why the file can't be used: it can't be read, isn't a valid entry, holds a credential, names a class "
            "restore refuses, or names a class that isn't registered"
        ),
    )
    recipe: ComponentRecipe | TechniqueRecipe | None = Field(
        None,
        description=(
            "What the file saves, without who saved it; null when the file can't be used. Send it back changed to "
            "change the entry."
        ),
    )

    @field_serializer("recipe")
    def _serialize_recipe(self, recipe: ComponentRecipe | TechniqueRecipe | None) -> dict[str, Any] | None:
        # Who saved an entry is attribution kept in its file, so it isn't shown.
        if recipe is None:
            return None
        return recipe.model_dump(mode="json", exclude_none=True, exclude={"owner"})


class UpdateSavedEntryRequest(BaseModel):
    """A saved entry's new recipe, which keeps its name, its class or attack type, and who saved it."""

    model_config = ConfigDict(extra="forbid")

    expected_version: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="The version GET returned, so a file that changed since then isn't overwritten",
    )
    recipe: ComponentRecipe | TechniqueRecipe = Field(
        ...,
        description=(
            "The recipe that replaces the saved one: the recipe GET returned, changed. A field left out is cleared, "
            "except owner, which keeps who saved the entry. The class or attack type, the converter a copy copies, "
            "and who saved the entry can't change."
        ),
    )


class UpdateSavedTargetRequest(UpdateSavedEntryRequest):
    """A saved target's new recipe, which can be required to keep the target's identity."""

    require_same_identity: bool = Field(
        False,
        description=(
            "Refuse new settings that would change the target's identity, before anything is saved or a test request "
            "is sent. An existing chat is tied to its target's identity, so it needs a new attack once that changes."
        ),
    )


class SavedEntryUpdateResponse(SavedEntryResponse):
    """A saved entry after an edit."""

    running: bool = Field(
        ...,
        description=(
            "Whether the entry was running, so the rebuilt one replaced it. False when it hadn't been restored, so the "
            "edit only saved it and the next apply or restart restores it."
        ),
    )
