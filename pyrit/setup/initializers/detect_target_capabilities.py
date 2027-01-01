# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Detect what every registered target supports when PyRIT starts."""

from pyrit.registry import TargetRegistry
from pyrit.setup.pyrit_initializer import PyRITInitializer


class DetectTargetCapabilities(PyRITInitializer):
    """
    Detect the capabilities of every registered target.

    This checks the targets one at a time with live requests, which can incur provider charges, and applies what
    each one supports. A target that can't be checked keeps the capabilities it had, and the reason is logged.

    Targets whose class has no capability checks, such as image, video, and speech targets, are skipped, and so
    are private targets, which belong to the user who created them.
    """

    background = True
    runs_last = True

    async def initialize_async(self) -> None:
        """Detect the capabilities of every registered target, one at a time."""
        await TargetRegistry.get_registry_singleton().detect_all_capabilities_async()
