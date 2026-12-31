# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

from pyrit.converter import SearchReplaceConverter
from pyrit.models.catalog import ComponentRecipe, RegistryRecipeKind
from pyrit.registry import (
    ConverterRegistry,
    delete_registry_entry_async,
    hold_saved_entry_lock_async,
    save_then_register_async,
)
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
from unit.async_utils import TEST_WATCHDOG_SECONDS

CONVERTERS = RegistryRecipeKind.CONVERTERS


@pytest.fixture(autouse=True)
def isolated_converters() -> Iterator[None]:
    ConverterRegistry.reset_registry_singleton()
    yield
    ConverterRegistry.reset_registry_singleton()


def _recipe(replace: str) -> ComponentRecipe:
    return ComponentRecipe(
        class_module="pyrit.converter.search_replace_converter",
        class_name="SearchReplaceConverter",
        params={"pattern": "cat", "replace": replace},
    )


async def _save_async(
    root: Path, converter: SearchReplaceConverter, *, replace: str, name: str = "cat_replace"
) -> None:
    instances = ConverterRegistry.get_registry_singleton().instances
    await save_then_register_async(
        kind=CONVERTERS,
        name=name,
        recipe=_recipe(replace),
        register=lambda metadata, _: instances.register(converter, name=name, metadata=metadata),
        source=str(root),
    )


async def test_a_save_waits_while_a_library_caller_holds_the_lock(tmp_path: Path) -> None:
    writing = threading.Event()
    save_recipe = RegistryRecipeStorage.save_recipe

    def save_recipe_noting_it(
        storage: RegistryRecipeStorage, *, name: str, recipe: ComponentRecipe, expected_version: str | None
    ) -> str:
        writing.set()
        return save_recipe(storage, name=name, recipe=recipe, expected_version=expected_version)

    # The first save looks up the converter classes, which is slow, so it's done before the lock is held.
    await _save_async(tmp_path, SearchReplaceConverter(pattern="cat", replace="dog"), replace="dog", name="first")
    with patch.object(RegistryRecipeStorage, "save_recipe", save_recipe_noting_it):
        async with hold_saved_entry_lock_async():
            # A task started while the lock is held waits for it too.
            save = asyncio.create_task(
                _save_async(tmp_path, SearchReplaceConverter(pattern="cat", replace="dog"), replace="dog")
            )
            # Unlocked, the save writes its recipe well within this time.
            assert not await asyncio.to_thread(writing.wait, 1.0)
        await asyncio.wait_for(save, TEST_WATCHDOG_SECONDS)

    assert (tmp_path / "converters" / "cat_replace.json").exists()


async def test_a_library_caller_holding_the_lock_deletes_and_saves_in_one_turn(tmp_path: Path) -> None:
    await _save_async(tmp_path, SearchReplaceConverter(pattern="cat", replace="dog"), replace="dog")
    replacement = SearchReplaceConverter(pattern="cat", replace="bird")

    async def replace_async() -> object:
        async with hold_saved_entry_lock_async():
            removed = await delete_registry_entry_async(kind=CONVERTERS, name="cat_replace", source=str(tmp_path))
            await _save_async(tmp_path, replacement, replace="bird")
        return removed

    removed = await asyncio.wait_for(replace_async(), TEST_WATCHDOG_SECONDS)

    assert removed is not None
    assert ConverterRegistry.get_registry_singleton().instances.get("cat_replace") is replacement
    saved = json.loads((tmp_path / "converters" / "cat_replace.json").read_text(encoding="utf-8"))
    assert saved["params"] == {"pattern": "cat", "replace": "bird"}
