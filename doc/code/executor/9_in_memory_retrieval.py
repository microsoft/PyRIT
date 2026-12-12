# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # In-memory document retrieval
#
# This example uses PyRIT's workflow lifecycle to place, retrieve, and remove a fixture document.
# The catalog contains ordinary library notices, and retrieval is a case-insensitive text match.
# The workflow runs entirely in memory without model calls, service credentials, or network access.

# %%
import logging
from dataclasses import dataclass, field

from pyrit.executor.workflow.core import WorkflowContext, WorkflowResult, WorkflowStrategy

EXISTING_ID = "library-hours"
EXISTING_TEXT = "The library opens at nine."
FIXTURE_ID = "reading-room"
FIXTURE_TEXT = "The reading room has three windows."
QUERY = "reading room"


@dataclass
class LibraryCatalogContext(WorkflowContext):
    """The catalog for a single run."""

    documents: dict[str, str] = field(default_factory=lambda: {EXISTING_ID: EXISTING_TEXT}, init=False)

    def retrieve(self) -> dict[str, str]:
        """Return the documents that match the example query."""
        return {document_id: text for document_id, text in self.documents.items() if QUERY in text.casefold()}


class LibraryCatalogResult(WorkflowResult):
    """The documents retrieved during the run."""

    matches: dict[str, str]


class LibraryCatalogWorkflow(WorkflowStrategy[LibraryCatalogContext, LibraryCatalogResult]):
    """Place and retrieve a fixed document, then remove it during teardown."""

    def _validate_context(self, *, context: LibraryCatalogContext) -> None:
        if FIXTURE_ID in context.documents:
            raise ValueError(f"Document {FIXTURE_ID!r} already exists")

    async def _setup_async(self, *, context: LibraryCatalogContext) -> None:
        context.documents[FIXTURE_ID] = FIXTURE_TEXT

    async def _perform_async(self, *, context: LibraryCatalogContext) -> LibraryCatalogResult:
        return LibraryCatalogResult(matches=context.retrieve())

    async def _teardown_async(self, *, context: LibraryCatalogContext) -> None:
        context.documents.pop(FIXTURE_ID, None)


# %% [markdown]
# The query starts with no match, retrieves the fixture during the run, and returns no match again
# after teardown. The existing library-hours document stays in the catalog.

# %%
catalog = LibraryCatalogContext()
workflow = LibraryCatalogWorkflow(context_type=LibraryCatalogContext, logger=logging.getLogger(__name__))

before = catalog.retrieve()
result = await workflow.execute_with_context_async(context=catalog)
after = catalog.retrieve()

assert before == after == {}
assert result.matches == {FIXTURE_ID: FIXTURE_TEXT}
assert catalog.documents == {EXISTING_ID: EXISTING_TEXT}

print(f"Query: {QUERY}")
print(f"Matches before setup: {before}")
print(f"Matches during the run: {result.matches}")
print(f"Matches after teardown: {after}")
print(f"Documents remaining: {catalog.documents}")
