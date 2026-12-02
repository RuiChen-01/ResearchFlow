"""Offline MCP process fixture: all chunks, queries and vector hits are synthetic."""

from contextlib import asynccontextmanager

from researchflow.retrieval.embedding import QueryEmbeddingResult
from researchflow.retrieval.evidence import LibraryTools
from researchflow.retrieval.index import SearchHit
from researchflow.retrieval.server import create_server
from researchflow.tests.test_embedding import chunk, profile


class FixtureIndex:
    async def search(self, query, options=None):
        if options and options.document_id == "f" * 64:
            return ()
        return (
            SearchHit(
                chunk=chunk(
                    "Synthetic evidence states that attention uses queries and keys."
                ),
                score=0.5,
            ),
        )

    async def get_evidence(self, document_id, chunk_id, document_revision):
        item = chunk("Synthetic evidence states that attention uses queries and keys.")
        return (
            item
            if (document_id, chunk_id, document_revision)
            == (item.document_id, item.chunk_id, item.document_revision)
            else None
        )


async def embed(text):
    return QueryEmbeddingResult(
        status="embedded", profile=profile(), values=(1.0, 0.0), token_count=4
    )


@asynccontextmanager
async def tools():
    yield LibraryTools("fixture", profile(), embed, FixtureIndex())


if __name__ == "__main__":
    create_server(tools_factory=tools).run(transport="stdio")
