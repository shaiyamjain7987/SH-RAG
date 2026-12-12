"""FAISS vector store for indexing and searching document chunk embeddings."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from src.text_chunker import TextChunk


@dataclass(frozen=True)
class SearchResult:
    """A retrieved document chunk paired with its similarity score."""

    chunk: TextChunk
    score: float


class FaissVectorStore:
    """Stores normalized chunk embeddings in a FAISS IndexFlatIP index."""

    def __init__(self, dimension: int | None = None) -> None:
        if dimension is not None and dimension <= 0:
            raise ValueError("dimension must be greater than 0.")
        self._index: faiss.IndexFlatIP | None = (
            faiss.IndexFlatIP(dimension) if dimension is not None else None
        )
        self._chunks: list[TextChunk] = []

    @property
    def size(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    @property
    def dimension(self) -> int | None:
        """Return the embedding dimension of the underlying FAISS index."""
        return int(self._index.d) if self._index is not None else None

    def add(self, embeddings: np.ndarray, chunks: Sequence[TextChunk]) -> None:
        """Add embedding vectors and corresponding TextChunk metadata to FAISS."""
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks must have the same length.")
        if len(chunks) == 0:
            return

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("embeddings must be a 2D array of shape (n, dim).")

        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        elif vectors.shape[1] != self._index.d:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._index.d}, got {vectors.shape[1]}."
            )

        self._index.add(vectors)
        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        """Search FAISS for the top-k most similar chunks to the query vector."""
        if self._index is None or not self._chunks or top_k <= 0:
            return []

        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        if query_vec.ndim != 2 or query_vec.shape[1] != self._index.d:
            raise ValueError(
                f"Query embedding must have shape (1, {self._index.d}), got {query_vec.shape}."
            )

        limit = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query_vec, limit)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self._chunks):
                results.append(SearchResult(chunk=self._chunks[idx], score=float(score)))
        return results

    def clear(self) -> None:
        """Remove all vectors and chunk metadata from the store."""
        self._index = None
        self._chunks.clear()

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        if self._index is None or not self._chunks:
            raise ValueError("Cannot save an empty vector store.")

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(out_dir / "index.faiss"))
        with (out_dir / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump([asdict(chunk) for chunk in self._chunks], f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> FaissVectorStore:
        """Load a persisted FAISS index and chunk metadata from disk."""
        in_dir = Path(directory)
        index = faiss.read_index(str(in_dir / "index.faiss"))
        with (in_dir / "chunks.json").open("r", encoding="utf-8") as f:
            raw_chunks = json.load(f)

        store = cls()
        store._index = index
        store._chunks = [TextChunk(**item) for item in raw_chunks]
        return store
