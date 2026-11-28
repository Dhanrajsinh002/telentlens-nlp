"""Grounded RAG Q&A and JD-to-Resume semantic matching pipelines."""

import re
from typing import AsyncIterator, Optional
from app.hf_client import hf_service
from app.normalizer import normalizer
from app.schemas import Citation, JDMatchResponse, RAGAskResponse
from app.vector_store import FAISSVectorStore, vector_store

RAG_SYSTEM_PROMPT = (
    "You are TalentLens AI, a technical recruitment assistant. "
    "Answer ONLY using the provided <context> chunks. "
    "Cite supporting sources inline as [filename #chunk_index]. "
    "If the context does not contain the answer, clearly say you don't have enough evidence."
)

STOPWORDS = {
    "what", "does", "this", "candidate", "hold", "have", "related", "about",
    "with", "from", "that", "which", "their", "experience", "tell", "give",
    "show", "describe", "the", "and", "for", "are", "how", "any", "did",
}


def _to_citations(hits: list[dict]) -> list[Citation]:
    return [
        Citation(
            doc_id=h["doc_id"],
            filename=h["filename"],
            chunk_index=h["chunk_index"],
            score=round(h["score"], 4),
            snippet=h["text"][:280],
        )
        for h in hits
    ]


def _build_context_block(hits: list[dict]) -> str:
    lines = [
        f"[{h['filename']} #{h['chunk_index']} | score={h['score']:.2f}]\n{h['text']}"
        for h in hits
    ]
    return "<context>\n" + "\n\n".join(lines) + "\n</context>"


def _heuristic_rag_answer(question: str, hits: list[dict]) -> str:
    if not hits:
        return "No indexed resume documents found yet. Please upload a CV first so I can answer questions about it."

    q_terms = {
        w for w in re.findall(r"[a-z0-9\+\#\.]{2,}", question.lower()) if w not in STOPWORDS
    }
    combined_text = " ".join(h["text"] for h in hits)
    matched_skills = normalizer.extract_skills_from_text(combined_text)

    # Extract distinct sentences/bullets ranked by overlap with the question terms
    raw_sentences = re.split(r"(?<=[.!?])\s+|\s*•\s*", combined_text)
    scored_points: list[tuple[int, str]] = []
    seen: set[str] = set()
    for sent in raw_sentences:
        cleaned = " ".join(sent.split()).strip("•- ")
        if len(cleaned) < 20 or cleaned.lower() in seen:
            continue
        seen.add(cleaned.lower())
        lower = cleaned.lower()
        overlap = sum(1 for t in q_terms if t in lower)
        scored_points.append((overlap, cleaned))

    scored_points.sort(key=lambda item: item[0], reverse=True)
    top_points = [pt for _, pt in scored_points[:3]]

    lines = ["Based on the uploaded resume, here is what I found:"]
    if matched_skills:
        lines.append(f"• Relevant Skills Detected: {', '.join(matched_skills[:10])}")
    for pt in top_points:
        lines.append(f"• {pt}")

    if hf_service.is_configured and hf_service.last_error:
        lines.append(
            f"\n(Note: Hugging Face API fell back to local summary because: {hf_service.last_error})"
        )
    elif not hf_service.is_configured:
        lines.append("\n(Note: Running in local summary mode — add HF_TOKEN in .env for full LLM chat.)")

    return "\n".join(lines)


async def answer_rag_question(
    question: str,
    doc_id: Optional[str] = None,
    top_k: int = 4,
    store: FAISSVectorStore = vector_store,
) -> RAGAskResponse:
    """Retrieve relevant FAISS chunks and synthesize a grounded answer."""
    q_vec = await hf_service.embed_texts([question])
    hits = store.search(q_vec[0], top_k=top_k, doc_id=doc_id)
    citations = _to_citations(hits)

    if not hits:
        return RAGAskResponse(
            answer="No matching document chunks found. Please upload a resume first.",
            generation_mode="heuristic_fallback",
            citations=[],
        )

    if hf_service.is_configured:
        try:
            prompt = f"{_build_context_block(hits)}\n\nQuestion: {question}"
            answer = await hf_service.chat_complete(
                system_prompt=RAG_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.1,
            )
            return RAGAskResponse(answer=answer, generation_mode="huggingface", citations=citations)
        except Exception:
            pass

    return RAGAskResponse(
        answer=_heuristic_rag_answer(question, hits),
        generation_mode="heuristic_fallback",
        citations=citations,
    )


async def stream_rag_question(
    question: str,
    doc_id: Optional[str] = None,
    top_k: int = 4,
    store: FAISSVectorStore = vector_store,
) -> tuple[list[Citation], AsyncIterator[str]]:
    """Retrieve FAISS citations and return an async token stream for SSE."""
    q_vec = await hf_service.embed_texts([question])
    hits = store.search(q_vec[0], top_k=top_k, doc_id=doc_id)
    citations = _to_citations(hits)

    async def token_generator() -> AsyncIterator[str]:
        if not hits:
            yield "No matching document chunks found. Please upload a resume first."
            return

        if hf_service.is_configured:
            try:
                prompt = f"{_build_context_block(hits)}\n\nQuestion: {question}"
                async for token in hf_service.stream_chat(
                    system_prompt=RAG_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=0.1,
                ):
                    yield token
                return
            except Exception:
                pass

        # Stream heuristic fallback word-by-word so SSE UX remains testable offline
        fallback_text = _heuristic_rag_answer(question, hits)
        for word in fallback_text.split(" "):
            yield word + " "

    return citations, token_generator()


async def match_job_description(
    job_description: str,
    doc_id: Optional[str] = None,
    top_k: int = 5,
    store: FAISSVectorStore = vector_store,
) -> JDMatchResponse:
    """Compute FAISS semantic similarity + skill-gap analysis against a JD."""
    jd_skills = normalizer.extract_skills_from_text(job_description)
    docs = store.list_documents()
    target_docs = [d for d in docs if d["doc_type"] == "resume" and (not doc_id or d["doc_id"] == doc_id)]

    candidate_skills: set[str] = set()
    for d in target_docs:
        candidate_skills.update(d.get("skills", []))

    matched = sorted(s for s in jd_skills if s in candidate_skills)
    missing = sorted(s for s in jd_skills if s not in candidate_skills)
    coverage_pct = round((len(matched) / len(jd_skills)) * 100.0, 1) if jd_skills else 0.0

    jd_vec = await hf_service.embed_texts([job_description])
    hits = store.search(jd_vec[0], top_k=top_k, doc_id=doc_id, doc_type="resume")
    citations = _to_citations(hits)

    avg_sim = (sum(h["score"] for h in hits) / len(hits)) * 100.0 if hits else 0.0
    # Blend FAISS vector similarity (50%) and normalized skill overlap (50%)
    semantic_score = round(min(100.0, (0.5 * avg_sim) + (0.5 * coverage_pct)), 1)

    if hf_service.is_configured and hits:
        try:
            prompt = (
                f"Job Description:\n{job_description[:3000]}\n\n"
                f"Matched Skills: {matched}\nMissing Skills: {missing}\n"
                f"{_build_context_block(hits)}\n\n"
                "Give a concise 3-bullet assessment: strengths, gaps, and interview focus areas."
            )
            feedback = await hf_service.chat_complete(
                system_prompt="You are a sharp technical recruiter. Be concise and grounded in the context.",
                user_prompt=prompt,
                temperature=0.2,
                max_tokens=350,
            )
            return JDMatchResponse(
                semantic_match_score=semantic_score,
                jd_skills=jd_skills,
                matched_skills=matched,
                missing_skills=missing,
                skill_coverage_pct=coverage_pct,
                ai_feedback=feedback,
                generation_mode="huggingface",
                evidence_chunks=citations,
            )
        except Exception:
            pass

    feedback = (
        f"Matched {len(matched)}/{len(jd_skills)} JD skills ({coverage_pct}%). "
        f"Top gaps to address: {', '.join(missing[:6]) if missing else 'None detected'}."
    )
    return JDMatchResponse(
        semantic_match_score=semantic_score,
        jd_skills=jd_skills,
        matched_skills=matched,
        missing_skills=missing,
        skill_coverage_pct=coverage_pct,
        ai_feedback=feedback,
        generation_mode="heuristic_fallback",
        evidence_chunks=citations,
    )
