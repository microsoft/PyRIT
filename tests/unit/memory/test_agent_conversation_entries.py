# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.memory.memory_models import AgentMessageEntry
from pyrit.models import MessagePiece


def test_message_entry_requires_a_conversation_id() -> None:
    with pytest.raises(ValueError, match="conversation"):
        AgentMessageEntry(MessagePiece(role="user", original_value="Hi", sequence=0))
