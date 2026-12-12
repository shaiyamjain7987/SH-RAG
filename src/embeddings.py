"""Generate dense numerical vector embeddings for text chunks and queries."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from src.text_chunker import TextChunk

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingModel:
    """Converts text chunks and queries into float32 embedding vectors."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        """Return the output embedding vector dimension."""
        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        dim = get_dim()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimension for {self.model_name}.")
        return int(dim)

    def embed_texts(
        self,
        texts: Sequence[str],
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode a sequence of strings into a 2D float32 numpy array."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_chunks(
        self,
        chunks: Sequence[TextChunk],
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode TextChunk objects into a 2D float32 numpy array."""
        return self.embed_texts([chunk.text for chunk in chunks], normalize=normalize)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Encode a single search query into a (1, dim) float32 numpy array."""
        return self.embed_texts([query], normalize=normalize)
