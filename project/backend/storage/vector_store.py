"""Simple local vector store for retrieval over frame insights."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
EMBED_DIM = 256


@dataclass
class VectorDoc:
    """Document row tracked in the local vector index."""

    doc_id: str
    text: str
    metadata: Dict


def _hash_embedding(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministic lightweight embedding for local-only POC."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec

    for token in tokens:
        slot = hash(token) % dim
        vec[slot] += 1.0

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


class LocalVectorStore:
    """In-memory FAISS-backed search with pure numpy fallback."""

    def __init__(self) -> None:
        self.docs: List[VectorDoc] = []
        self.vectors = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.index = faiss.IndexFlatIP(EMBED_DIM) if faiss else None

    def add(self, doc_id: str, text: str, metadata: Dict) -> None:
        emb = _hash_embedding(text)
        self.docs.append(VectorDoc(doc_id=doc_id, text=text, metadata=metadata))
        self.vectors = np.vstack([self.vectors, emb])
        if self.index is not None:
            self.index.add(emb.reshape(1, -1))

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if not self.docs:
            return []

        q = _hash_embedding(query)
        if self.index is not None:
            scores, indices = self.index.search(q.reshape(1, -1), min(top_k, len(self.docs)))
            pairs = [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx >= 0]
        else:
            # Numpy cosine similarity fallback when FAISS is unavailable.
            sims = self.vectors @ q
            order = np.argsort(-sims)[: min(top_k, len(self.docs))]
            pairs = [(int(i), float(sims[i])) for i in order]

        results: List[Dict] = []
        for idx, score in pairs:
            doc = self.docs[idx]
            results.append({"score": round(score, 4), "text": doc.text, "metadata": doc.metadata})
        return results


STORE = LocalVectorStore()
