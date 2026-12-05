# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import patch
from uuid import uuid4

from pyrit.memory import MemoryInterface
from pyrit.memory.memory_session import MemorySession
from pyrit.models import SeedDatasetSummary, SeedObjective, SeedOrigin, SeedPrompt, SeedSimulatedConversation


async def test_dataset_origins_aggregate_without_seed_hydration(sqlite_instance: MemoryInterface) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedPrompt(value="local", dataset_name="mixed", origin=SeedOrigin.LOCAL),
            SeedPrompt(value="unknown", dataset_name="mixed", origin=SeedOrigin.UNKNOWN),
        ],
        added_by="test",
    )
    with patch.object(sqlite_instance, "get_seeds_async", side_effect=AssertionError("No hydration")):
        summaries = await sqlite_instance.get_seed_dataset_summaries_async()
    assert summaries[0].origins == ("local", "unknown")
    assert summaries[0].logical_examples == summaries[0].seed_pieces == 2


async def test_get_seed_dataset_summaries_avoids_metadata_row_multiplication(
    sqlite_instance: MemoryInterface,
):
    """Metadata projection returns one row per stored seed, not a modality/harm Cartesian product."""
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedPrompt(value="prompt one", dataset_name="dataset", data_type="text", harm_categories=["harm"]),
            SeedPrompt(value="prompt two", dataset_name="dataset", data_type="reasoning", harm_categories=["harm"]),
            SeedPrompt(
                value="https://example.com/three", dataset_name="dataset", data_type="url", harm_categories=["harm"]
            ),
        ],
        added_by="tester",
    )

    original_execute = MemorySession.execute
    captured_rows: list[object] = []

    def execute(session, statement, *args, **kwargs):
        result = original_execute(session, statement, *args, **kwargs)

        original_mappings = getattr(result, "mappings", None)
        if original_mappings:

            def mappings_wrapper():
                m_result = original_mappings()
                original_all = m_result.all

                def all_rows():
                    rows = original_all()
                    captured_rows.extend(rows)
                    return rows

                m_result.all = all_rows
                return m_result

            result.mappings = mappings_wrapper

        original_all = result.all

        def all_rows():
            rows = original_all()
            captured_rows.extend(rows)
            return rows

        result.all = all_rows
        return result

    with patch.object(MemorySession, "execute", execute):
        summaries = await sqlite_instance.get_seed_dataset_summaries_async()

    assert len(captured_rows) == 3
    assert len(summaries) == 1
    assert summaries[0].seed_pieces == 3
    assert summaries[0].modalities == ("reasoning", "text", "url")
    assert summaries[0].harm_categories == ("harm",)


async def test_summary_counts_rows_by_their_main_seed(sqlite_instance: MemoryInterface) -> None:
    """A row with an objective counts once however many objectives it has; other seeds are attached prompts."""
    two_objectives, objective_and_turns, prompt_turns = uuid4(), uuid4(), uuid4()
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value="first", dataset_name="rows", prompt_group_id=two_objectives),
            SeedObjective(value="second", dataset_name="rows", prompt_group_id=two_objectives),
            SeedObjective(value="goal", dataset_name="rows", prompt_group_id=objective_and_turns),
            SeedPrompt(value="turn one", dataset_name="rows", prompt_group_id=objective_and_turns, sequence=0),
            SeedPrompt(value="turn two", dataset_name="rows", prompt_group_id=objective_and_turns, sequence=1),
            SeedPrompt(value="prompt", dataset_name="rows", prompt_group_id=prompt_turns, sequence=0),
            SeedSimulatedConversation(
                dataset_name="rows",
                prompt_group_id=prompt_turns,
                num_turns=2,
                sequence=1,
                adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
            ),
            SeedPrompt(value="alone", dataset_name="rows"),
        ],
        added_by="tester",
    )

    [summary] = await sqlite_instance.get_seed_dataset_summaries_async()

    assert (summary.logical_examples, summary.seed_pieces, summary.objectives) == (4, 8, 3)
    assert (summary.objective_rows, summary.prompt_rows, summary.attached_prompts) == (2, 2, 4)
    assert summary.seed_types == ("objective", "prompt", "simulated_conversation")
    assert SeedDatasetSummary.count_attached_prompts(seed_pieces=3, rows=1) == 2
