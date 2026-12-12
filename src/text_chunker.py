"""Overlapping text chunking utilities to preserve context across boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.document_loader import DocumentPage


@dataclass(frozen=True)
class TextChunk:
    """A text chunk with source document and character-offset metadata."""

    text: str
    file_name: str
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int


def _iter_chunk_spans(
    text_length: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """Compute (start, end) character spans with fixed overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")
    if text_length <= 0:
        return []

    step = chunk_size - chunk_overlap
    spans: list[tuple[int, int]] = []
    start = 0

    while start < text_length:
        end = min(start + chunk_size, text_length)
        spans.append((start, end))
        if end >= text_length:
            break
        start += step

    return spans


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping character chunks.

    For example, with chunk_size=1000 and chunk_overlap=150 on a 5000-character
    string, chunk 1 covers [0:1000], chunk 2 covers [850:1850], and so on.
    """
    if not text or not text.strip():
        return []

    spans = _iter_chunk_spans(len(text), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [text[start:end] for start, end in spans if text[start:end].strip()]


def chunk_documents(
    pages: Sequence[DocumentPage],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk extracted PDF pages while preserving file name and page number."""
    chunks: list[TextChunk] = []

    for page in pages:
        spans = _iter_chunk_spans(
            len(page.text),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunk_idx = 0
        for start, end in spans:
            piece = page.text[start:end]
            if not piece.strip():
                continue
            chunks.append(
                TextChunk(
                    text=piece,
                    file_name=page.file_name,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_idx += 1

    return chunks
