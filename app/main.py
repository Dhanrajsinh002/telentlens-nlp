"""FastAPI application entrypoint for TalentLens-NLP."""

import io
import json
import uuid
import pdfplumber
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from app.chunker import chunk_text
from app.config import get_settings
from app.extractor import extract_structured_resume
from app.hf_client import hf_service
from app.rag import answer_rag_question, match_job_description, stream_rag_question
from app.schemas import (
    ExtractCVResponse,
    IndexedDocumentInfo,
    JDMatchRequest,
    JDMatchResponse,
    RAGAskRequest,
    RAGAskResponse,
)
from app.vector_store import vector_store

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Hybrid Resume Parser, FAISS RAG Engine & JD Matcher powered by FastAPI + Hugging Face",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _extract_raw_text(filename: str, raw_bytes: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n".join(pages)
    if lower.endswith(".txt") or lower.endswith(".md"):
        return raw_bytes.decode("utf-8", errors="ignore")
    raise HTTPException(status_code=400, detail="Only PDF, TXT, and MD files are supported.")


@app.get("/health")
async def health_check() -> dict:
    """Service health and configuration summary."""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "hf_configured": hf_service.is_configured,
        "hf_last_error": hf_service.last_error,
        "faiss_vectors": vector_store.index.ntotal,
        "indexed_documents": len(vector_store.documents),
    }


@app.post("/api/v1/extract-cv", response_model=ExtractCVResponse)
async def extract_cv(file: UploadFile = File(...)) -> ExtractCVResponse:
    """Parse a CV (PDF/TXT), normalize skills, and index chunks into local FAISS."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    raw_bytes = await file.read()
    raw_text = _extract_raw_text(file.filename, raw_bytes)
    if not raw_text.strip():
        raise HTTPException(status_code=422, detail="Could not extract readable text from file.")

    resume, mode = await extract_structured_resume(raw_text)
    doc_id = str(uuid.uuid4())[:8]

    chunks = chunk_text(
        doc_id=doc_id,
        filename=file.filename,
        doc_type="resume",
        text=raw_text,
    )
    embeddings = await hf_service.embed_texts([c.text for c in chunks])
    indexed_count = vector_store.add_document(
        doc_id=doc_id,
        filename=file.filename,
        doc_type="resume",
        chunks=chunks,
        embeddings=embeddings,
        skills=resume.skills,
    )

    return ExtractCVResponse(
        doc_id=doc_id,
        filename=file.filename,
        extraction_mode=mode,
        chunks_indexed=indexed_count,
        resume=resume,
    )


@app.post("/api/v1/match-jd", response_model=JDMatchResponse)
async def match_jd(payload: JDMatchRequest) -> JDMatchResponse:
    """Compare a Job Description against indexed resumes via FAISS + skill overlap."""
    return await match_job_description(
        job_description=payload.job_description,
        doc_id=payload.doc_id,
        top_k=payload.top_k,
    )


@app.post("/api/v1/rag/ask", response_model=RAGAskResponse)
async def rag_ask(payload: RAGAskRequest) -> RAGAskResponse:
    """Answer a question grounded in indexed resume chunks."""
    return await answer_rag_question(
        question=payload.question,
        doc_id=payload.doc_id,
        top_k=payload.top_k,
    )


@app.post("/api/v1/rag/ask/stream")
async def rag_ask_stream(payload: RAGAskRequest) -> StreamingResponse:
    """Stream grounded RAG tokens and source citations over Server-Sent Events (SSE)."""
    citations, token_gen = await stream_rag_question(
        question=payload.question,
        doc_id=payload.doc_id,
        top_k=payload.top_k,
    )

    async def event_stream():
        # Emit citations first so the UI can show source pills immediately
        yield f"data: {json.dumps({'citations': [c.model_dump() for c in citations]})}\n\n"
        async for token in token_gen:
            yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/documents", response_model=list[IndexedDocumentInfo])
async def list_documents() -> list[IndexedDocumentInfo]:
    """List all documents currently stored in the local FAISS index."""
    return [IndexedDocumentInfo(**doc) for doc in vector_store.list_documents()]


@app.delete("/api/v1/documents")
async def clear_documents() -> dict:
    """Clear the local FAISS index and metadata."""
    vector_store.clear()
    return {"status": "cleared"}
