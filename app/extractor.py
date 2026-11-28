"""Hybrid Regex + Hugging Face LLM structured resume extractor with self-healing."""

import json
import re
from typing import Literal
from pydantic import ValidationError
from app.hf_client import hf_service
from app.normalizer import normalizer
from app.schemas import StructuredResume

REGEX_PATTERNS = {
    "email": re.compile(r"[\w.\-+]+@[\w.\-]+\.\w+"),
    "phone": re.compile(r"(?:\+?\d{1,3}[\s\-.]?)?\(?\d{3,5}\)?[\s\-.]?\d{3,4}[\s\-.]?\d{3,4}"),
    "linkedin": re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w\-]+", re.IGNORECASE),
    "github": re.compile(r"(?:https?://)?(?:www\.)?github\.com/[\w\-]+", re.IGNORECASE),
    "years": re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE),
}


def extract_deterministic_entities(raw_text: str) -> dict:
    """Extract zero-token deterministic fields via pre-compiled regex."""
    data: dict = {}

    if m := REGEX_PATTERNS["email"].search(raw_text):
        data["email"] = m.group(0)
    if m := REGEX_PATTERNS["phone"].search(raw_text):
        data["phone"] = m.group(0).strip()
    if m := REGEX_PATTERNS["linkedin"].search(raw_text):
        data["linkedin_url"] = m.group(0)
    if m := REGEX_PATTERNS["github"].search(raw_text):
        data["github_url"] = m.group(0)
    if m := REGEX_PATTERNS["years"].search(raw_text):
        try:
            data["total_experience_years"] = float(m.group(1))
        except ValueError:
            pass

    return data


def _merge_deterministic(resume: StructuredResume, det: dict) -> StructuredResume:
    if not resume.email and "email" in det:
        resume.email = det["email"]
    if not resume.phone and "phone" in det:
        resume.phone = det["phone"]
    if not resume.linkedin_url and "linkedin_url" in det:
        resume.linkedin_url = det["linkedin_url"]
    if not resume.github_url and "github_url" in det:
        resume.github_url = det["github_url"]
    if resume.total_experience_years == 0.0 and "total_experience_years" in det:
        resume.total_experience_years = det["total_experience_years"]
    return resume


def heuristic_extract_resume(raw_text: str, det: dict) -> StructuredResume:
    """Offline fallback extractor using regex, line heuristics, and taxonomy matching."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    full_name = lines[0][:80] if lines else "Candidate"
    summary = " ".join(lines[1:4])[:400] if len(lines) > 1 else ""
    skills = normalizer.extract_skills_from_text(raw_text)

    resume = StructuredResume(
        full_name=full_name,
        summary=summary,
        skills=skills,
    )
    return _merge_deterministic(resume, det)


async def extract_structured_resume(
    raw_text: str, max_retries: int = 2
) -> tuple[StructuredResume, Literal["huggingface", "heuristic_fallback"]]:
    """Extract structured resume JSON via HF LLM with Pydantic validation & retries."""
    det = extract_deterministic_entities(raw_text)
    clean_text = " ".join(raw_text.split())[:10000]

    if not hf_service.is_configured:
        return heuristic_extract_resume(raw_text, det), "heuristic_fallback"

    schema_hint = json.dumps(StructuredResume.model_json_schema(), indent=2)
    system_prompt = (
        "You are a precise resume parser. Return ONLY valid JSON matching this schema:\n"
        f"{schema_hint}\n"
        "Do not include markdown commentary outside JSON."
    )

    user_prompt = f"Extract structured resume JSON from:\n{clean_text}"
    last_error = ""

    for attempt in range(max_retries + 1):
        prompt = user_prompt
        if last_error:
            prompt += (
                f"\n\nPrevious JSON failed Pydantic validation with:\n{last_error}\n"
                "Fix the fields and return valid JSON only."
            )

        try:
            raw_reply = await hf_service.chat_complete(
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=1100,
            )
            parsed_dict = hf_service.extract_json_block(raw_reply)
            resume = StructuredResume.model_validate(parsed_dict)
            resume = _merge_deterministic(resume, det)
            # Combine LLM-extracted skills with deterministic taxonomy hits
            combined_skills = list(resume.skills) + normalizer.extract_skills_from_text(raw_text)
            resume.skills = normalizer.normalize_skills(combined_skills)
            return resume, "huggingface"
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)
            if attempt == max_retries:
                break
        except Exception:
            break

    return heuristic_extract_resume(raw_text, det), "heuristic_fallback"
