# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Detect what every registered target supports when PyRIT starts."""

from pyrit.setup.capability_detection import start_capability_detection
from pyrit.setup.pyrit_initializer import InitializerDefaultsInfo, PyRITInitializer


class DetectTargetCapabilities(PyRITInitializer):
    """
    Detect the capabilities of every registered target in the background.

    List this initializer last, so every target is registered before it runs. It returns at once, then checks
    the targets one at a time with live requests, which can incur provider charges, and applies what each one
    supports. A target that can't be checked keeps its declared capabilities, and the reason is logged.

    Targets whose class has no capability checks, such as image, video, and speech targets, are skipped, and so
    are private targets, which belong to the user who created them. A short-lived process may exit before
    detection finishes.
    """

    async def initialize_async(self) -> None:
        """Start detection and return without waiting for it."""
        start_capability_detection()

    async def get_dynamic_default_values_info_async(self) -> InitializerDefaultsInfo:
        """
        Report no default values or global variables without running ``initialize_async``, which sends requests.

        Returns:
            InitializerDefaultsInfo: Empty ``default_values`` and ``global_variables`` lists.
        """
        return {"default_values": [], "global_variables": []}
