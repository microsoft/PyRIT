# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Deprecated ``load_default_datasets`` initializer, renamed to ``load_datasets``."""

from pyrit.common import print_deprecation_message

# Import the module, not the class: initializer discovery registers every initializer class a module exposes.
from pyrit.setup.initializers import load_datasets


class LoadDefaultDatasets(load_datasets.LoadDatasets):
    """Deprecated: use ``LoadDatasets`` (``load_datasets``) instead; will be removed in 1.5.0."""

    async def initialize_async(self) -> None:
        """Warn that this initializer is deprecated, then load datasets like ``LoadDatasets``."""
        print_deprecation_message(
            old_item="LoadDefaultDatasets (load_default_datasets)",
            new_item="LoadDatasets (load_datasets)",
            removed_in="1.5.0",
        )
        await super().initialize_async()
