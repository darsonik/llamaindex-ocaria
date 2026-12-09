"""Pydantic request and response schemas for the FastAPI backend."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from analyst.generate.answer import CitedChunk
from analyst.generate.calculator import CalculationResult


class AskFilters(BaseModel):
    """Optional user-supplied filing filters for `/v1/ask`."""

    company: str | None = None
    company_slug: str | None = None
    fiscal_year: int | None = None
    doc_type: str | None = None
    document_ids: list[str] | None = None


class AskRequest(BaseModel):
    """Request body for `POST /v1/ask`."""

    question: str = Field(..., min_length=3, max_length=2000)
    filters: AskFilters | None = None


class HealthResponse(BaseModel):
    """Response payload for `GET /healthz`."""

    status: str
    database: str
    document_count: int
    bm25_loaded: bool
    bm25_chunk_count: int


class DocumentItem(BaseModel):
    """Single filing entry returned by `GET /v1/documents`."""

    id: str
    company_slug: str
    company_name: str
    doc_name: str
    doc_type: str
    fiscal_year: int | None = None
    fiscal_quarter: int | None = None
    source: str
    page_count: int
    parse_tier: str | None = None
    parsed_at: datetime | None = None


class SignedPdfResponse(BaseModel):
    """Short-lived signed PDF download URL returned by `GET /v1/documents/{id}/pdf`."""

    document_id: str
    doc_name: str
    url: str
    expires_in: int


class ChunkResponse(BaseModel):
    """Hydrated chunk payload returned by `GET /v1/chunks/{id}`."""

    chunk_id: str
    document_id: str
    doc_name: str
    company_slug: str
    doc_type: str
    fiscal_year: int | None = None
    fiscal_quarter: int | None = None
    page_number: int
    chunk_type: str
    section_path: str = ""
    contextual_header: str = ""
    content: str
    bboxes: list[dict[str, float]] = Field(default_factory=list)
    token_count: int = 0


class QueryResponse(BaseModel):
    """Saved shareable query payload returned by `GET /v1/queries/{id}`."""

    id: str
    question: str
    plan: dict[str, Any] | None = None
    answer: str | None = None
    grounding: dict[str, Any] | None = None
    calculations: list[CalculationResult] = Field(default_factory=list)
    insufficient_evidence: bool = False
    latency_ms: float | None = None
    cost_usd: float | None = None
    created_at: datetime | None = None
    citations: list[CitedChunk] = Field(default_factory=list)


class QueryHistoryItem(BaseModel):
    """Summary entry returned by `GET /v1/queries`."""

    id: str
    question: str
    answer: str | None = None
    grounding: dict[str, Any] | None = None
    insufficient_evidence: bool = False
    latency_ms: float | None = None
    cost_usd: float | None = None
    created_at: datetime | None = None
    citation_count: int = 0
    doc_names: list[str] = Field(default_factory=list)


class DeleteQueryResponse(BaseModel):
    """Response payload returned by `DELETE /v1/queries/{id}`."""

    deleted_id: str


class ClearHistoryResponse(BaseModel):
    """Response payload returned by `DELETE /v1/queries`."""

    deleted_count: int


class EvalRunSummary(BaseModel):
    """Summary entry returned by `GET /v1/eval/runs`."""

    id: str
    config_name: str
    config: dict[str, Any] = Field(default_factory=dict)
    git_sha: str | None = None
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    result_count: int = 0


class EvalResultItem(BaseModel):
    """Single per-question eval result returned inside `EvalRunDetail`."""

    id: str
    financebench_id: str
    predicted_answer: str | None = None
    correct: bool | None = None
    page_recall_at_5: float | None = None
    citation_precision: float | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    created_at: datetime | None = None
    doc_name: str | None = None
    question_type: str | None = None
    question: str | None = None
    gold_answer: str | None = None
    gold_pages: list[dict[str, Any]] = Field(default_factory=list)


class EvalRunDetail(BaseModel):
    """Detailed eval run payload returned by `GET /v1/eval/runs/{id}`."""

    id: str
    config_name: str
    config: dict[str, Any] = Field(default_factory=dict)
    git_sha: str | None = None
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    results: list[EvalResultItem] = Field(default_factory=list)


class UploadDocumentResponse(BaseModel):
    """Response payload returned by `POST /v1/documents/upload`."""

    status: Literal["ingested", "skipped"]
    document: DocumentItem
    chunk_count: int
    bm25_chunk_count: int


class DeleteDocumentResponse(BaseModel):
    """Response payload returned by `DELETE /v1/documents/{id}`."""

    deleted_id: str
    doc_name: str
    remaining_documents: int
    bm25_chunk_count: int
