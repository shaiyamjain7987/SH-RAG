"""End-to-end RAG pipeline combining FAISS retrieval with Groq LLM generation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence

from dotenv import load_dotenv
from groq import Groq

from src.document_loader import load_uploaded_pdfs
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.text_chunker import chunk_documents
from src.vector_store import FaissVectorStore, SearchResult

load_dotenv()

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
DEFAULT_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")

SYSTEM_PROMPT = (
    "You are Pip, a warm, friendly, and helpful document-reading assistant. "
    "Answer the user's question clearly and concisely using only the provided document context. "
    "Cite the file name and page number for supporting facts. "
    "If the answer is not in the context, kindly let the user know."
)


@dataclass(frozen=True)
class RAGResponse:
    """Generated LLM answer paired with supporting retrieved chunks."""

    answer: str
    sources: list[SearchResult]


def format_context(results: Sequence[SearchResult]) -> str:
    """Format retrieved chunks with file name and page number metadata."""
    blocks = [
        (
            f"[{idx}] File: {item.chunk.file_name} | Page: {item.chunk.page_number} "
            f"| Score: {item.score:.3f}\n{item.chunk.text}"
        )
        for idx, item in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


class RAGPipeline:
    """Coordinates PDF ingestion, FAISS retrieval, and Groq answer generation."""

    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        groq_api_key: str | None = None,
        groq_model: str = DEFAULT_GROQ_MODEL,
        embedder: EmbeddingModel | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingModel(embedding_model_name)
        self.vector_store = FaissVectorStore()
        self.groq_model = groq_model
        self._api_key = (groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self._client: Groq | None = Groq(api_key=self._api_key) if self._api_key else None

    @property
    def indexed_chunks(self) -> int:
        """Return the total number of indexed chunks in FAISS."""
        return self.vector_store.size

    def set_api_key(self, api_key: str) -> None:
        """Set or update the Groq API key at runtime."""
        cleaned = api_key.strip()
        self._api_key = cleaned
        self._client = Groq(api_key=cleaned) if cleaned else None

    def ingest_pdfs(
        self,
        uploaded_files: Sequence[str | Path | BinaryIO],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> int:
        """Load PDFs, chunk pages, embed chunks, and store vectors in FAISS."""
        pages = load_uploaded_pdfs(uploaded_files)
        chunks = chunk_documents(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            return 0

        embeddings = self.embedder.embed_chunks(chunks)
        self.vector_store.add(embeddings, chunks)
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 4) -> list[SearchResult]:
        """Retrieve the top-k most relevant chunks from FAISS for a query."""
        if not query.strip() or self.vector_store.size == 0:
            return []
        query_vector = self.embedder.embed_query(query)
        return self.vector_store.search(query_vector, top_k=top_k)

    def _prepare_completion_args(
        self,
        query: str,
        top_k: int,
    ) -> tuple[list[dict[str, str]], list[SearchResult]]:
        """Validate inputs, retrieve chunks, and build Groq chat messages."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty.")
        if self._client is None:
            raise ValueError(
                "GROQ_API_KEY is not configured in .env. Please add it to your environment."
            )

        results = self.retrieve(cleaned_query, top_k=top_k)
        if not results:
            return [], []

        context = format_context(results)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {cleaned_query}",
            },
        ]
        return messages, results

    def answer(
        self,
        query: str,
        top_k: int = 4,
        temperature: float = 0.2,
    ) -> RAGResponse:
        """Retrieve relevant context and generate a grounded answer via Groq."""
        messages, results = self._prepare_completion_args(query, top_k=top_k)
        if not results:
            return RAGResponse(
                answer="No indexed document context was found. Upload a PDF first.",
                sources=[],
            )

        completion = self._client.chat.completions.create(
            model=self.groq_model,
            temperature=temperature,
            messages=messages,
        )
        content = completion.choices[0].message.content or ""
        return RAGResponse(answer=content.strip(), sources=results)

    def stream_answer(
        self,
        query: str,
        top_k: int = 4,
        temperature: float = 0.2,
    ) -> tuple[Iterator[str], list[SearchResult]]:
        """Retrieve relevant context and stream grounded answer chunks from Groq."""
        messages, results = self._prepare_completion_args(query, top_k=top_k)
        if not results:
            def _empty_notice() -> Iterator[str]:
                yield "No indexed document context was found. Upload a PDF first."

            return _empty_notice(), []

        stream = self._client.chat.completions.create(
            model=self.groq_model,
            temperature=temperature,
            messages=messages,
            stream=True,
        )

        def _token_generator() -> Iterator[str]:
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta

        return _token_generator(), results

    def reset(self) -> None:
        """Clear all indexed vectors and metadata."""
        self.vector_store.clear()

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.wav",
    ) -> str:
        """Transcribe recorded audio bytes into text using Groq Whisper."""
        if self._client is None:
            raise ValueError(
                "GROQ_API_KEY is not configured in .env. Please add it to your environment."
            )
        if not audio_bytes:
            return ""

        transcription = self._client.audio.transcriptions.create(
            model=DEFAULT_STT_MODEL,
            file=(filename, audio_bytes),
        )
        return (getattr(transcription, "text", "") or "").strip()
