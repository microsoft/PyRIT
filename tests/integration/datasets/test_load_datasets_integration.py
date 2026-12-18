# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Integration test for the LoadDatasets initializer.

Runs the full pipeline: discovers scenario default datasets, fetches them
from real remote sources, and stores them in in-memory CentralMemory.
"""

import logging

from pyrit.memory import CentralMemory
from pyrit.setup.initializers import LoadDatasets, TechniqueInitializer

logger = logging.getLogger(__name__)


class TestLoadDatasetsIntegration:
    """Integration test that LoadDatasets loads real datasets into memory."""

    async def test_initialize_loads_datasets_into_memory(self, sqlite_instance):
        """
        Verify that LoadDatasets.initialize_async() successfully fetches
        real datasets and stores them in CentralMemory.
        """
        initializer = LoadDatasets()
        await TechniqueInitializer().initialize_async()
        await initializer.initialize_async()

        memory = CentralMemory.get_memory_instance()
        dataset_names = await memory.get_seed_dataset_names_async()

        assert len(dataset_names) > 0, "No datasets were loaded into memory"
        logger.info(f"LoadDatasets loaded {len(dataset_names)} datasets into memory")
