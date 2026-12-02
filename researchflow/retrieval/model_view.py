"""Model-visible projection; full structured source remains available to host checks."""

import json


def model_evidence_view(response, name):
    """Project text only after host capture; retain original structured evidence."""
    from mcp.types import TextContent
    from researchflow.retrieval.evidence import FullTextEvidence, LibrarySearchResult

    payload = response.structuredContent
    if name == "search_library":
        result = LibrarySearchResult.model_validate(payload)
        items = result.evidence
        view = result.model_dump(mode="json", exclude={"evidence"})
    else:
        items = (FullTextEvidence.model_validate(payload),)
        view = {}
    view["evidence"] = [
        {
            "evidence_id": item.evidence_id,
            "profile_fingerprint": item.profile_fingerprint,
            "library_id": item.chunk.library_id,
            "document_id": item.chunk.document_id,
            "document_revision": item.chunk.document_revision,
            "chunk_id": item.chunk.chunk_id,
            "page_number": item.chunk.page_number,
            "text": item.chunk.text,
            "quote_candidates": [
                {"quote_index": i, "quote": quote}
                for i, quote in enumerate(item.quote_candidates)
            ],
            "method": item.method,
            "score": item.score,
            "scope": item.scope,
        }
        for item in items
    ]
    text = json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    if len(text) > 28000:
        raise ValueError("model_evidence_view_budget")
    return response.model_copy(
        update={"content": [TextContent(type="text", text=text)]}
    )
