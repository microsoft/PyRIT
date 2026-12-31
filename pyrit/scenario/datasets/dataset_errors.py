# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a run raises when it can't use its datasets."""


class DatasetConstraintError(ValueError):
    """Raised when a scenario can't use the datasets or seed groups of a run."""


class MissingDatasetError(DatasetConstraintError):
    """Raised when a run needs a dataset that isn't stored, naming that dataset."""

    def __init__(self, message: str, *, dataset_name: str) -> None:
        """
        Initialize the error.

        Args:
            message (str): The error message.
            dataset_name (str): The dataset that isn't stored.
        """
        super().__init__(message)
        self.dataset_name = dataset_name
