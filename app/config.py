"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for TalentLens-NLP."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "TalentLens-NLP"
    app_version: str = "1.0.0"

    hf_token: str = ""
    hf_chat_model: str = "Qwen/Qwen2.5-7B-Instruct"
    hf_embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    faiss_index_dir: str = "data/faiss_store"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
