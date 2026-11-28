"""Async Hugging Face Inference API client with deterministic local fallbacks."""

import asyncio
import hashlib
import json
import random
import re
from typing import AsyncIterator, Optional
import numpy as np
from huggingface_hub import AsyncInferenceClient
from app.config import get_settings


def _normalize_l2(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)


def local_hashed_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic character/word n-gram projection used when HF_TOKEN is unset."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9\+\#\.]+", text.lower())
    if not tokens:
        return vec

    # Include unigrams and bigrams so semantic phrases overlap cleanly
    grams = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    return _normalize_l2(vec)


class HuggingFaceService:
    """Wrapper around HuggingFace AsyncInferenceClient with retries and fallbacks."""

    def __init__(self) -> None:
        settings = get_settings()
        self.token = settings.hf_token.strip()
        self.chat_model = settings.hf_chat_model
        self.embedding_model = settings.hf_embedding_model
        self.embedding_dim = settings.embedding_dim
        self._client: Optional[AsyncInferenceClient] = (
            AsyncInferenceClient(token=self.token) if self.token else None
        )
        self.last_error: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    async def _with_retry(self, fn, max_retries: int = 2):
        for attempt in range(max_retries + 1):
            try:
                result = await fn()
                self.last_error = None
                return result
            except Exception as exc:
                self.last_error = str(exc).splitlines()[0][:220]
                if attempt == max_retries:
                    raise
                await asyncio.sleep((2**attempt) + random.uniform(0.0, 0.3))

    async def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an (N, dim) L2-normalized float32 matrix of embeddings."""
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        if not self._client:
            return np.vstack([local_hashed_embedding(t, self.embedding_dim) for t in texts])

        try:
            vectors: list[np.ndarray] = []
            for text in texts:
                raw = await self._with_retry(
                    lambda t=text: self._client.feature_extraction(
                        t[:2000], model=self.embedding_model
                    )
                )
                arr = np.asarray(raw, dtype=np.float32)
                if arr.ndim == 2:
                    arr = arr.mean(axis=0)
                elif arr.ndim > 2:
                    arr = arr.reshape(-1, arr.shape[-1]).mean(axis=0)
                vectors.append(_normalize_l2(arr))
            return np.vstack(vectors)
        except Exception:
            # Graceful fallback keeps FAISS operational if HF rate-limits or is offline
            return np.vstack([local_hashed_embedding(t, self.embedding_dim) for t in texts])

    async def chat_complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 900,
    ) -> str:
        """Run a non-streaming Hugging Face chat completion."""
        if not self._client:
            raise RuntimeError("HF_TOKEN is not configured")

        response = await self._with_retry(
            lambda: self._client.chat_completion(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        return response.choices[0].message.content or ""

    async def stream_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> AsyncIterator[str]:
        """Yield generated text tokens via Hugging Face streaming API."""
        if not self._client:
            raise RuntimeError("HF_TOKEN is not configured")

        try:
            stream = await self._client.chat_completion(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            self.last_error = None
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            self.last_error = str(exc).splitlines()[0][:220]
            raise

    @staticmethod
    def extract_json_block(raw_text: str) -> dict:
        """Strip optional markdown fences and parse JSON cleanly."""
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)


hf_service = HuggingFaceService()
