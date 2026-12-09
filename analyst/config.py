"""Application configuration loaded from environment variables and `.env`."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INLINE_COMMENT_RE = re.compile(r"\s+#.*$")
MAX_HNSW_VECTOR_DIMENSIONS = 2000


def _strip_inline_comment(value: Any) -> Any:
    """Strip whitespace and trailing inline `# comment` annotations from string settings."""
    if isinstance(value, str):
        return _INLINE_COMMENT_RE.sub("", value).strip()
    return value


class Settings(BaseSettings):
    """Typed runtime settings for ingestion, retrieval, generation, and storage."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llama_cloud_api: str = ""

    fireworks_api_key: str = ""
    fireworks_base_url: str = "https://api.fireworks.ai/inference/v1"
    fireworks_llm_model: str = ""
    fireworks_judge_model: str = ""
    fireworks_embed_model: str = "accounts/fireworks/models/qwen3-embedding-8b"
    fireworks_rerank_model: str = "accounts/fireworks/models/qwen3-reranker-8b"
    embed_dimensions: int = 1024

    supabase_url: str = ""
    supabase_service_role_key: str = ""
    supabase_db_url: str = ""
    supabase_storage_bucket: str = "filings"

    financebench_dir: Path = Path("data/financebench")
    bm25_local_dir: Path = Path("output/bm25s_index")

    api_auth_token: str = ""
    cors_origins: str = "http://localhost:3000"
    signed_url_expires_in: int = 3600
    max_upload_mb: int = 50
    max_upload_pages: int = 400

    @field_validator(
        "llama_cloud_api",
        "fireworks_api_key",
        "fireworks_base_url",
        "fireworks_llm_model",
        "fireworks_judge_model",
        "fireworks_embed_model",
        "fireworks_rerank_model",
        "supabase_url",
        "supabase_service_role_key",
        "supabase_db_url",
        "supabase_storage_bucket",
        "api_auth_token",
        "cors_origins",
        mode="before",
    )
    @classmethod
    def _clean_string_setting(cls, value: Any) -> Any:
        return _strip_inline_comment(value)

    @field_validator("embed_dimensions")
    @classmethod
    def _validate_embed_dimensions(cls, value: int) -> int:
        if not 1 <= value <= MAX_HNSW_VECTOR_DIMENSIONS:
            raise ValueError(
                f"embed_dimensions must be between 1 and {MAX_HNSW_VECTOR_DIMENSIONS} "
                f"(got {value}); pgvector HNSW vector indexes cap at {MAX_HNSW_VECTOR_DIMENSIONS}."
            )
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        """Return parsed list of allowed CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
