"""Local persistent FAISS vector store for chunk retrieval and cosine scoring."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional
import faiss
import numpy as np
from app.chunker import TextChunk
from app.config import get_settings


class FAISSVectorStore:
    """Manages a local FAISS IndexFlatIP (cosine similarity) with JSON metadata."""

    def __init__(self, index_dir: Optional[str] = None, dim: Optional[int] = None) -> None:
        settings = get_settings()
        self.index_dir = Path(index_dir or settings.faiss_index_dir)
        self.dim = dim or settings.embedding_dim
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "metadata.json"

        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)
        self.chunks: list[dict] = []
        self.documents: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.chunks = payload.get("chunks", [])
            self.documents = payload.get("documents", {})

    def _save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(
            json.dumps({"chunks": self.chunks, "documents": self.documents}, indent=2),
            encoding="utf-8",
        )

    def add_document(
        self,
        doc_id: str,
        filename: str,
        doc_type: str,
        chunks: list[TextChunk],
        embeddings: np.ndarray,
        skills: list[str] | None = None,
    ) -> int:
        """Add chunk embeddings to the FAISS index and persist metadata."""
        if not chunks or embeddings.shape[0] == 0:
            return 0

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Expected embedding dim {self.dim}, got {vectors.shape[1]}")

        self.index.add(vectors)
        for chunk in chunks:
            self.chunks.append(asdict(chunk))

        self.documents[doc_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "doc_type": doc_type,
            "chunk_count": len(chunks),
            "skills": skills or [],
        }
        self._save()
        return len(chunks)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        doc_id: Optional[str] = None,
        doc_type: Optional[str] = None,
    ) -> list[dict]:
        """Return top-k matching chunks filtered by optional doc_id or doc_type."""
        if self.index.ntotal == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        # Over-fetch when filtering so filtered results still reach top_k
        fetch_k = min(self.index.ntotal, max(top_k * 5, 25)) if (doc_id or doc_type) else min(self.index.ntotal, top_k)
        scores, indices = self.index.search(q, fetch_k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if doc_id and chunk["doc_id"] != doc_id:
                continue
            if doc_type and chunk["doc_type"] != doc_type:
                continue
            results.append(
                {
                    **chunk,
                    "score": float(max(0.0, min(1.0, score))),
                }
            )
            if len(results) >= top_k:
                break

        return results

    def list_documents(self) -> list[dict]:
        """Return metadata for all indexed documents."""
        return list(self.documents.values())

    def clear(self) -> None:
        """Reset the local FAISS index and metadata store."""
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks = []
        self.documents = {}
        if self.index_path.exists():
            self.index_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()


vector_store = FAISSVectorStore()
