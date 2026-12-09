"""Fireworks AI client for chat JSON-schema output, embeddings, and reranking."""

import re
from collections.abc import Sequence
from typing import Any, TypeVar

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from analyst.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)

_TRANSIENT_OPENAI_ERRORS = (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    InternalServerError,
)


def _is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


def _strip_code_fences(raw_text: str) -> str:
    return _CODE_FENCE_RE.sub("", raw_text).strip()

QUERY_EMBED_INSTRUCTION = (
    "Instruct: Given a question about a company's financial filing, "
    "retrieve passages that answer it\nQuery: "
)


class RerankResult(BaseModel):
    """Single scored candidate returned by Fireworks `/v1/rerank`."""

    index: int
    relevance_score: float
    document: str | None = None


class FireworksClient:
    """Unified wrapper over Fireworks OpenAI-compatible endpoints and `/v1/rerank`."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        openai_client: OpenAI | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._openai = openai_client or OpenAI(
            api_key=self.settings.fireworks_api_key,
            base_url=self.settings.fireworks_base_url,
        )
        self._http = http_client or httpx.Client(timeout=60.0)

    def _validate_vector_dimensions(self, vector: Sequence[float]) -> list[float]:
        result = [float(x) for x in vector]
        if len(result) != self.settings.embed_dimensions:
            raise ValueError(
                f"Expected {self.settings.embed_dimensions}-dim embedding, got {len(result)}"
            )
        return result

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Embed a single non-empty batch with retry on transient Fireworks API errors."""
        @retry(
            reraise=True,
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(_TRANSIENT_OPENAI_ERRORS),
        )
        def _call() -> Any:
            return self._openai.embeddings.create(
                model=self.settings.fireworks_embed_model,
                input=batch,
                dimensions=self.settings.embed_dimensions,
            )

        response = _call()
        if not response.data:
            raise RuntimeError("Fireworks embeddings response contained no vectors")
        sorted_data = sorted(response.data, key=lambda item: item.index)
        return [self._validate_vector_dimensions(item.embedding) for item in sorted_data]

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Embed document chunks with explicit `dimensions=1024` and no query prefix."""
        if not texts:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        items = [text.strip() for text in texts]
        if any(not text for text in items):
            raise ValueError("embed_documents received an empty or whitespace-only text")

        vectors: list[list[float]] = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a retrieval query using the asymmetric query instruction prefix."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("embed_query received an empty or whitespace-only query")
        prefixed_query = f"{QUERY_EMBED_INSTRUCTION}{cleaned}"
        return self._embed_batch([prefixed_query])[0]

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        response_model: type[T],
        *,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> tuple[T, dict[str, int]]:
        """Invoke a Fireworks chat model with JSON-schema output and parse into `response_model`."""
        target_model = model or self.settings.fireworks_llm_model
        schema = response_model.model_json_schema()

        @retry(
            reraise=True,
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(_TRANSIENT_OPENAI_ERRORS),
        )
        def _call() -> Any:
            return self._openai.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=temperature,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "schema": schema,
                    },
                },
            )

        response = _call()
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Fireworks chat completion returned empty content")

        parsed = response_model.model_validate_json(_strip_code_fences(content))
        raw_usage = getattr(response, "usage", None)
        usage = {
            "prompt_tokens": int(getattr(raw_usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(raw_usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(raw_usage, "total_tokens", 0) or 0),
        }
        return parsed, usage

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int = 8,
    ) -> list[RerankResult]:
        """Rerank candidate passages via Fireworks `/v1/rerank`."""
        if not documents:
            return []
        if top_n < 1:
            raise ValueError("top_n must be >= 1")

        url = f"{self.settings.fireworks_base_url.rstrip('/')}/rerank"
        payload = {
            "model": self.settings.fireworks_rerank_model,
            "query": query,
            "documents": list(documents),
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.fireworks_api_key}",
            "Content-Type": "application/json",
        }

        @retry(
            reraise=True,
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception(_is_retryable_http_error),
        )
        def _post() -> dict[str, Any]:
            resp = self._http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()

        body = _post()
        raw_items = body.get("data")
        if raw_items is None:
            raw_items = body.get("results", [])
        return [RerankResult.model_validate(item) for item in raw_items]
