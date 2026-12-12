"""PDF document ingestion utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentPage:
    """Extracted text and metadata for a single PDF page."""

    file_name: str
    page_number: int
    text: str


def _resolve_file_name(
    source: str | Path | BinaryIO,
    file_name: str | None = None,
) -> str:
    """Determine the original PDF file name from a path or uploaded stream."""
    if file_name:
        return Path(file_name).name
    if isinstance(source, (str, Path)):
        return Path(source).name

    raw_name = getattr(source, "name", None)
    if isinstance(raw_name, str) and raw_name.strip():
        return Path(raw_name).name
    return "uploaded.pdf"


def load_pdf(
    uploaded_file: str | Path | BinaryIO,
    file_name: str | None = None,
    skip_empty: bool = True,
) -> list[DocumentPage]:
    """Read a PDF file or uploaded stream and extract text page by page.

    Args:
        uploaded_file: Path to a PDF file or a binary file-like object (e.g., Streamlit UploadedFile).
        file_name: Optional override for the stored original file name.
        skip_empty: When True, omit pages whose extracted text is blank.

    Returns:
        A list of DocumentPage items containing file_name, 1-based page_number, and text.
    """
    original_name = _resolve_file_name(uploaded_file, file_name=file_name)

    if isinstance(uploaded_file, (str, Path)):
        reader = PdfReader(str(uploaded_file))
    else:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)

    pages: list[DocumentPage] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if skip_empty and not text:
            continue
        pages.append(
            DocumentPage(
                file_name=original_name,
                page_number=page_number,
                text=text,
            )
        )
    return pages


def load_uploaded_pdfs(
    uploaded_files: Sequence[str | Path | BinaryIO],
    skip_empty: bool = True,
) -> list[DocumentPage]:
    """Extract pages from multiple uploaded PDF files."""
    all_pages: list[DocumentPage] = []
    for pdf in uploaded_files:
        all_pages.extend(load_pdf(pdf, skip_empty=skip_empty))
    return all_pages
