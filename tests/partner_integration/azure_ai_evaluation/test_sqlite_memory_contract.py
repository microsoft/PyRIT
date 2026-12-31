# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Contract tests for SQLiteMemory used by azure-ai-evaluation.

The azure-ai-evaluation RedTeam class initializes PyRIT memory during __init__:
    CentralMemory.set_memory_instance(SQLiteMemory())

Multiple modules also access memory via CentralMemory.get_memory_instance().
These tests validate both the memory lifecycle contract and the query methods
the SDK calls to store/retrieve attack results, scores, and conversations.

Memory query methods the SDK needs. Their synchronous versions were removed in PyRIT 1.4.0:
- get_scenario_results_async(): _scenario_orchestrator.py (partial result recovery)
- add_scores_to_memory_async(): _rai_scorer.py (score storage)
- get_message_pieces_async(): _foundry_result_processor.py (conversation retrieval)
- get_conversation_messages_async(): _callback_chat_target.py (multi-turn history)
"""

from pyrit.memory import CentralMemory, SQLiteMemory


class TestMemoryLifecycleContract:
    """Validate CentralMemory/SQLiteMemory interface stability."""

    async def test_sqlite_memory_default_constructor_async(self):
        """RedTeam.__init__ calls SQLiteMemory() with no args."""
        memory = SQLiteMemory()
        assert memory is not None
        await memory.dispose_engine_async()

    async def test_sqlite_memory_in_memory_constructor_async(self):
        """Partner tests use SQLiteMemory(db_path=':memory:')."""
        memory = SQLiteMemory(db_path=":memory:")
        assert memory is not None
        await memory.dispose_engine_async()

    async def test_central_memory_set_and_get_instance_async(self):
        """RedTeam.__init__ sets memory; formatting_utils.py and _rai_scorer.py retrieve it."""
        memory = SQLiteMemory(db_path=":memory:")
        CentralMemory.set_memory_instance(memory)
        retrieved = CentralMemory.get_memory_instance()
        assert retrieved is memory
        await memory.dispose_engine_async()

    async def test_sqlite_memory_has_disable_embedding_async(self):
        """Test fixtures call disable_embedding() on SQLiteMemory."""
        memory = SQLiteMemory(db_path=":memory:")
        assert hasattr(memory, "disable_embedding")
        assert callable(memory.disable_embedding)
        memory.disable_embedding()
        await memory.dispose_engine_async()

    async def test_sqlite_memory_has_reset_database_async(self):
        """Test fixtures reset the database of SQLiteMemory."""
        memory = SQLiteMemory(db_path=":memory:")
        assert hasattr(memory, "reset_database_async")
        assert callable(memory.reset_database_async)
        await memory.dispose_engine_async()


class TestMemoryQueryMethodContract:
    """Validate that memory query methods used by azure-ai-evaluation exist.

    These tests verify method existence and callability on the memory interface.
    The SDK calls these methods to store/retrieve attack results, scores,
    and conversation history during red team scans.
    """

    async def test_memory_has_get_scenario_results_async(self):
        """_scenario_orchestrator.py reads scenario results by ID."""
        memory = SQLiteMemory(db_path=":memory:")
        assert callable(memory.get_scenario_results_async)
        await memory.dispose_engine_async()

    async def test_memory_has_add_scores_to_memory_async(self):
        """_rai_scorer.py saves its scores."""
        memory = SQLiteMemory(db_path=":memory:")
        assert callable(memory.add_scores_to_memory_async)
        await memory.dispose_engine_async()

    async def test_memory_has_get_message_pieces_async(self):
        """_foundry_result_processor.py reads a conversation's pieces."""
        memory = SQLiteMemory(db_path=":memory:")
        assert callable(memory.get_message_pieces_async)
        await memory.dispose_engine_async()

    async def test_memory_has_get_conversation_async(self):
        """_callback_chat_target.py reads a conversation's messages."""
        memory = SQLiteMemory(db_path=":memory:")
        assert callable(memory.get_conversation_messages_async)
        await memory.dispose_engine_async()

    async def test_get_conversation_returns_list_async(self, sqlite_instance):
        """An unknown conversation returns an empty list."""
        result = await sqlite_instance.get_conversation_messages_async(conversation_id="nonexistent-id")
        assert isinstance(result, list)

    async def test_get_message_pieces_returns_list_async(self, sqlite_instance):
        """An unknown conversation returns an empty list."""
        result = await sqlite_instance.get_message_pieces_async(conversation_id="nonexistent-id")
        assert isinstance(result, list)
