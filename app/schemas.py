"""Strict Pydantic v2 schemas for extraction, RAG, and JD matching."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class WorkExperience(BaseModel):
    """Structured work history entry extracted from a resume."""

    company: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    achievements: list[str] = Field(default_factory=list)


class Education(BaseModel):
    """Structured education entry extracted from a resume."""

    institution: str = Field(..., min_length=1)
    degree: str = Field(..., min_length=1)
    graduation_year: Optional[str] = None
    score: Optional[str] = None


class StructuredResume(BaseModel):
    """Canonical resume payload produced by the hybrid regex + LLM extractor."""

    full_name: str = Field(default="Candidate")
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    total_experience_years: float = Field(default=0.0, ge=0.0, le=50.0)
    summary: str = Field(default="")
    skills: list[str] = Field(default_factory=list)
    experience: list[WorkExperience] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)


class ExtractCVResponse(BaseModel):
    """API response returned after parsing and indexing a CV."""

    doc_id: str
    filename: str
    extraction_mode: Literal["huggingface", "heuristic_fallback"]
    chunks_indexed: int
    resume: StructuredResume


class JDMatchRequest(BaseModel):
    """Request payload for matching a Job Description against indexed resumes."""

    doc_id: Optional[str] = Field(
        default=None,
        description="Optional specific resume doc_id to match against; searches all indexed resumes if omitted.",
    )
    job_description: str = Field(..., min_length=20, max_length=15000)
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    """Source chunk citation returned by FAISS retrieval."""

    doc_id: str
    filename: str
    chunk_index: int
    score: float
    snippet: str


class JDMatchResponse(BaseModel):
    """Semantic match score, normalized skill gap, and grounded AI assessment."""

    semantic_match_score: float = Field(ge=0.0, le=100.0)
    jd_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    skill_coverage_pct: float = Field(ge=0.0, le=100.0)
    ai_feedback: str
    generation_mode: Literal["huggingface", "heuristic_fallback"]
    evidence_chunks: list[Citation]


class RAGAskRequest(BaseModel):
    """Request payload for grounded RAG Q&A over indexed documents."""

    question: str = Field(..., min_length=2, max_length=2000)
    doc_id: Optional[str] = None
    top_k: int = Field(default=4, ge=1, le=15)


class RAGAskResponse(BaseModel):
    """Grounded RAG answer with retrieved source citations."""

    answer: str
    generation_mode: Literal["huggingface", "heuristic_fallback"]
    citations: list[Citation]


class IndexedDocumentInfo(BaseModel):
    """Summary metadata for a document stored in the local FAISS index."""

    doc_id: str
    filename: str
    doc_type: Literal["resume", "jd"]
    chunk_count: int
    skills: list[str] = Field(default_factory=list)
