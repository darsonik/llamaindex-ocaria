"""Query planning, hybrid retrieval, and reranking orchestration."""

import time
from collections.abc import Sequence
from typing import Any

import psycopg
from pydantic import BaseModel, Field

from analyst.providers.fireworks import FireworksClient
from analyst.retrieve.hybrid import RetrievalMode, RetrievedChunk, hybrid_retrieve
from analyst.retrieve.planner import (
    QueryPlan,
    ResolvedPlan,
    plan_query,
    resolve_candidate_documents,
)
from analyst.retrieve.rerank import rerank_chunks
from analyst.store.bm25_index import BM25Index
from analyst.store.db import fetch_companies_and_documents


class RetrievalConfig(BaseModel):
    """Configuration knobs for retrieval and ablation presets."""

    use_planner: bool = True
    mode: RetrievalMode = "hybrid"
    use_rerank: bool = True
    top_k_per_retriever: int = 50
    top_k_fused: int = 50
    rerank_top_n: int = 8
    rrf_k: int = 60


class RetrievalOutput(BaseModel):
    """End-to-end retrieval result for a single question."""

    question: str
    resolved_plan: ResolvedPlan | None = None
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    planner_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0


def retrieve_for_question(
    question: str,
    *,
    config: RetrievalConfig,
    conn: psycopg.Connection[dict[str, Any]],
    bm25_index: BM25Index,
    fireworks: FireworksClient,
    companies: Sequence[dict[str, Any]] | None = None,
    documents: Sequence[dict[str, Any]] | None = None,
    forced_document_ids: Sequence[str] | None = None,
) -> RetrievalOutput:
    """Execute the configured retrieval pipeline (planner -> hybrid -> rerank) for `question`."""
    started = time.perf_counter()

    resolved_plan: ResolvedPlan | None = None
    planner_usage: dict[str, int] = {}
    sub_queries = [question.strip()]
    allowed_doc_ids: Sequence[str] | None = forced_document_ids

    if config.use_planner:
        if companies is None or documents is None:
            loaded_companies, loaded_documents = fetch_companies_and_documents(conn)
            companies = loaded_companies if companies is None else companies
            documents = loaded_documents if documents is None else documents

        plan, planner_usage = plan_query(question, fireworks)
        resolved_plan = resolve_candidate_documents(plan, companies, documents)
        sub_queries = plan.sub_queries
        if forced_document_ids is None:
            allowed_doc_ids = (
                None if resolved_plan.used_fallback else resolved_plan.candidate_document_ids
            )

    candidates = hybrid_retrieve(
        sub_queries,
        conn=conn,
        bm25_index=bm25_index,
        fireworks=fireworks,
        allowed_document_ids=allowed_doc_ids,
        mode=config.mode,
        top_k_per_retriever=config.top_k_per_retriever,
        top_k_fused=config.top_k_fused,
        rrf_k=config.rrf_k,
    )

    chunks = (
        rerank_chunks(
            question,
            candidates,
            fireworks,
            top_n=config.rerank_top_n,
        )
        if config.use_rerank and candidates
        else candidates[: config.rerank_top_n]
    )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return RetrievalOutput(
        question=question,
        resolved_plan=resolved_plan,
        chunks=chunks,
        planner_usage=planner_usage,
        latency_ms=round(elapsed_ms, 2),
    )


__all__ = [
    "QueryPlan",
    "ResolvedPlan",
    "RetrievalConfig",
    "RetrievalMode",
    "RetrievalOutput",
    "RetrievedChunk",
    "hybrid_retrieve",
    "plan_query",
    "rerank_chunks",
    "resolve_candidate_documents",
    "retrieve_for_question",
]
