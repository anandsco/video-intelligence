"""Natural language query service backed by local vector retrieval."""

from __future__ import annotations

from typing import Dict

from storage.vector_store import STORE


def run_query(query: str, top_k: int = 5) -> Dict:
    """Search stored frame insights and return concise answer payload."""
    hits = STORE.search(query, top_k=top_k)
    if not hits:
        return {
            "query": query,
            "answer": "No matching insights found yet. Upload and process a video first.",
            "matches": [],
        }

    lines = []
    for hit in hits:
        meta = hit["metadata"]
        lines.append(
            f"frame {meta.get('frame')} (score {hit['score']}): {hit['text']}"
        )

    return {
        "query": query,
        "answer": "Relevant findings:\n" + "\n".join(lines),
        "matches": hits,
    }
