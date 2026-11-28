"""Skill canonicalization and data hygiene using Pandas and RapidFuzz."""

from pathlib import Path
from typing import Iterable
import pandas as pd
from rapidfuzz import fuzz, process

# Common shorthand aliases mapped before fuzzy matching
SKILL_ALIASES: dict[str, str] = {
    "reactjs": "React",
    "react.js": "React",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "postgres": "PostgreSQL",
    "pg": "PostgreSQL",
    "ts": "TypeScript",
    "js": "JavaScript",
    "py": "Python",
    "python3": "Python",
    "hf": "Hugging Face",
    "huggingface": "Hugging Face",
    "openai": "OpenAI API",
    "claude": "Claude API",
    "anthropic": "Claude API",
    "faiss-cpu": "FAISS",
    "tailwind": "Tailwind CSS",
    "ci4": "CodeIgniter",
}

DEFAULT_SKILLS: list[str] = [
    "Python", "FastAPI", "Django", "Flask", "React", "Next.js", "TypeScript",
    "JavaScript", "Node.js", "PostgreSQL", "MySQL", "Supabase", "pgvector",
    "FAISS", "Redis", "MongoDB", "Pandas", "NumPy", "OpenAI API", "Claude API",
    "Hugging Face", "RAG", "Prompt Engineering", "Docker", "AWS", "Git",
]


class SkillNormalizer:
    """Normalizes raw skill strings into canonical taxonomy names."""

    def __init__(self, taxonomy_path: str = "data/taxonomy_skills.csv") -> None:
        path = Path(taxonomy_path)
        if path.exists():
            df = pd.read_csv(path)
            df = df.dropna(subset=["skill_name"])
            self.canonical_skills: list[str] = (
                df["skill_name"].astype(str).str.strip().drop_duplicates().tolist()
            )
            self.skill_categories: dict[str, str] = dict(
                zip(
                    df["skill_name"].astype(str).str.strip(),
                    df["category"].fillna("Other").astype(str).str.strip(),
                )
            )
        else:
            self.canonical_skills = list(DEFAULT_SKILLS)
            self.skill_categories = {}

    def normalize_skills(
        self, raw_skills: Iterable[str], score_threshold: int = 86
    ) -> list[str]:
        """Deduplicate and map raw skill strings to canonical taxonomy names."""
        normalized: set[str] = set()

        for raw in raw_skills:
            cleaned = str(raw).strip()
            if not cleaned:
                continue

            alias_hit = SKILL_ALIASES.get(cleaned.lower())
            if alias_hit:
                normalized.add(alias_hit)
                continue

            match = process.extractOne(
                cleaned,
                self.canonical_skills,
                scorer=fuzz.token_sort_ratio,
            )
            if match and match[1] >= score_threshold:
                normalized.add(match[0])
            else:
                normalized.add(cleaned)

        return sorted(normalized)

    def extract_skills_from_text(self, text: str) -> list[str]:
        """Deterministically scan free text (e.g., a JD or resume) for taxonomy skills."""
        lower_text = f" {text.lower()} "
        found: set[str] = set()

        for skill in self.canonical_skills:
            token = skill.lower()
            # Word-boundary-friendly check for short names like 'Go' or 'Git'
            if len(token) <= 3:
                if f" {token} " in lower_text or f" {token}," in lower_text or f"({token})" in lower_text:
                    found.add(skill)
            elif token in lower_text:
                found.add(skill)

        for alias, canonical in SKILL_ALIASES.items():
            if f" {alias} " in lower_text or f" {alias}," in lower_text or f"/{alias}" in lower_text:
                found.add(canonical)

        return sorted(found)


normalizer = SkillNormalizer()
