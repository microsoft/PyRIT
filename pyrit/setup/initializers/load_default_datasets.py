# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Deprecated ``load_default_datasets`` initializer, renamed to ``load_datasets``."""

import logging

from pyrit.common import print_deprecation_message

# Import the module, not the class: initializer discovery registers every initializer class a module exposes.
from pyrit.setup.initializers import load_datasets

logger = logging.getLogger(__name__)


class LoadDefaultDatasets(load_datasets.LoadDatasets):
    """Deprecated: use ``LoadDatasets`` (``load_datasets``) instead; will be removed in 1.5.0."""

    # This name was released waiting for the load, so it still does.
    background = False

    async def initialize_async(self) -> None:
        """Warn that this initializer is deprecated, then load datasets like ``LoadDatasets``."""
        old_item = "LoadDefaultDatasets (load_default_datasets)"
        new_item = "LoadDatasets (load_datasets)"
        print_deprecation_message(old_item=old_item, new_item=new_item, removed_in="1.5.0")
        # Default warning filters hide a DeprecationWarning raised outside __main__, so servers and
        # notebooks that run this initializer would never show it; the log reaches them.
        logger.warning(f"{old_item} is deprecated and will be removed in 1.5.0. Use {new_item} instead.")
        await super().initialize_async()
