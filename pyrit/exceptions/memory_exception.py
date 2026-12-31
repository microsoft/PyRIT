# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.exceptions.exception_classes import PyritException


class MemoryDataException(PyritException):
    """
    Memory, or a scorer metrics file, holds a stored entry PyRIT cannot read without misrepresenting it.

    For example, a row links an identifier row that is missing, has no identifier JSON, or holds an
    unreadable legacy value. The stored data is damaged, not the request, so this is not a ``ValueError``.
    """

    def __init__(self, *, message: str) -> None:
        """
        Initialize a stored-data error.

        Args:
            message (str): The owning row, the link it holds, and what is wrong with the linked row.
        """
        super().__init__(status_code=500, message=message)
