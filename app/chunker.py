"""Overlapping text chunker preserving document metadata for RAG retrieval."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of document text with provenance metadata."""

    doc_id: str
    filename: str
    doc_type: str
    chunk_index: int
    text: str


def chunk_text(
    doc_id: str,
    filename: str,
    doc_type: str,
    text: str,
    max_chars: int = 600,
    overlap: int = 100,
) -> list[TextChunk]:
    """Split text into overlapping character chunks without severing boundaries."""
    if overlap >= max_chars:
        raise ValueError("overlap must be strictly smaller than max_chars")

    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[TextChunk] = []
    step = max_chars - overlap
    for idx, start in enumerate(range(0, len(normalized), step)):
        segment = normalized[start : start + max_chars].strip()
        if segment:
            chunks.append(
                TextChunk(
                    doc_id=doc_id,
                    filename=filename,
                    doc_type=doc_type,
                    chunk_index=idx,
                    text=segment,
                )
            )
        if start + max_chars >= len(normalized):
            break

    return chunks
