# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Integration test for the LoadDatasets initializer.

Runs the full pipeline: discovers scenario default datasets, fetches them
from real remote sources, and stores them in in-memory CentralMemory.
"""

import logging

from pyrit.memory import CentralMemory
from pyrit.registry import ScenarioRegistry
from pyrit.setup.initializers import LoadDatasets, TechniqueInitializer

logger = logging.getLogger(__name__)


class TestLoadDatasetsIntegration:
    """Integration test that LoadDatasets loads real datasets into memory."""

    async def test_initialize_loads_datasets_into_memory(self, sqlite_instance):
        """
        Verify that LoadDatasets.initialize_async() fetches every dataset the
        registered scenarios use and stores it in CentralMemory.
        """
        await TechniqueInitializer().initialize_async()
        await LoadDatasets().initialize_async()

        expected = {
            name
            for metadata in ScenarioRegistry.get_registry_singleton().get_all_registered_class_metadata()
            for name in metadata.default_datasets
        }
        stored = set(await CentralMemory.get_memory_instance().get_seed_dataset_names_async())

        # LoadDatasets raises if a dataset fails to load; also check that every scenario dataset is stored.
        assert expected, "No registered scenario uses a dataset by default"
        assert not expected - stored, f"Scenario datasets that didn't load: {sorted(expected - stored)}"
        logger.info(f"LoadDatasets loaded {len(stored)} datasets into memory")
