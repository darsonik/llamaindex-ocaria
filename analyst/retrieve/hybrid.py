"""Hybrid retrieval combining `bm25s` keyword search, pgvector cosine search, and RRF."""

from collections.abc import Sequence
from typing import Any, Literal

import psycopg
from pydantic import BaseModel, Field

from analyst.providers.fireworks import FireworksClient
from analyst.store.bm25_index import BM25Index
from analyst.store.db import dense_search_chunks, fetch_chunks_by_ids

RetrievalMode = Literal["bm25", "dense", "hybrid"]


class RetrievedChunk(BaseModel):
    """Hydrated retrieval result with provenance, bounding boxes, and ranking scores."""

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
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None

    @property
    def rerank_text(self) -> str:
        """Return contextual header + content passed to the reranker."""
        if self.contextual_header:
            return f"{self.contextual_header}\n{self.content}".strip()
        return self.content


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[str, Sequence[dict[str, Any]]]],
    *,
    k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse multiple `(source, hits)` ranked lists via Reciprocal Rank Fusion (`1 / (k + rank)`)."""
    if k < 0:
        raise ValueError("k must be >= 0")

    fused: dict[str, dict[str, Any]] = {}
    for source, hits in ranked_lists:
        for fallback_rank, hit in enumerate(hits, start=1):
            chunk_id = str(hit["chunk_id"])
            rank = int(hit.get("rank") or fallback_rank)
            entry = fused.setdefault(
                chunk_id,
                {
                    "chunk_id": chunk_id,
                    "bm25_rank": None,
                    "dense_rank": None,
                    "rrf_score": 0.0,
                },
            )
            entry["rrf_score"] += 1.0 / (k + rank)
            if source == "bm25":
                prev = entry["bm25_rank"]
                entry["bm25_rank"] = rank if prev is None else min(prev, rank)
            elif source == "dense":
                prev = entry["dense_rank"]
                entry["dense_rank"] = rank if prev is None else min(prev, rank)

    return sorted(
        fused.values(),
        key=lambda item: (-float(item["rrf_score"]), item["chunk_id"]),
    )


def hybrid_retrieve(
    sub_queries: Sequence[str],
    *,
    conn: psycopg.Connection[dict[str, Any]],
    bm25_index: BM25Index,
    fireworks: FireworksClient,
    allowed_document_ids: Sequence[str] | None = None,
    mode: RetrievalMode = "hybrid",
    top_k_per_retriever: int = 50,
    top_k_fused: int = 50,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Run BM25, dense pgvector, or hybrid RRF retrieval across `sub_queries` and hydrate chunks."""
    cleaned_queries = [q.strip() for q in sub_queries if q and q.strip()]
    if not cleaned_queries or top_k_fused < 1:
        return []
    if allowed_document_ids is not None and len(allowed_document_ids) == 0:
        return []

    allowed_set = {str(doc_id) for doc_id in allowed_document_ids} if allowed_document_ids is not None else None
    ranked_lists: list[tuple[str, Sequence[dict[str, Any]]]] = []

    for sub_query in cleaned_queries:
        if mode in ("bm25", "hybrid"):
            bm25_hits = bm25_index.search(
                sub_query,
                top_k=top_k_per_retriever,
                allowed_document_ids=allowed_set,
            )
            ranked_lists.append(("bm25", bm25_hits))

        if mode in ("dense", "hybrid"):
            query_vec = fireworks.embed_query(sub_query)
            dense_hits = dense_search_chunks(
                conn,
                query_vec,
                top_k=top_k_per_retriever,
                allowed_document_ids=allowed_document_ids,
            )
            ranked_lists.append(("dense", dense_hits))

    fused_entries = reciprocal_rank_fusion(ranked_lists, k=rrf_k)[:top_k_fused]
    if not fused_entries:
        return []

    hydrated = fetch_chunks_by_ids(conn, [item["chunk_id"] for item in fused_entries])
    results: list[RetrievedChunk] = []
    for item in fused_entries:
        row = hydrated.get(item["chunk_id"])
        if row is None:
            continue
        results.append(
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                doc_name=row["doc_name"],
                company_slug=row["company_slug"],
                doc_type=row["doc_type"],
                fiscal_year=row.get("fiscal_year"),
                fiscal_quarter=row.get("fiscal_quarter"),
                page_number=int(row["page_number"]),
                chunk_type=row["chunk_type"],
                section_path=row.get("section_path") or "",
                contextual_header=row.get("contextual_header") or "",
                content=row["content"],
                bboxes=list(row.get("bboxes") or []),
                token_count=int(row.get("token_count") or 0),
                bm25_rank=item["bm25_rank"],
                dense_rank=item["dense_rank"],
                rrf_score=float(item["rrf_score"]),
            )
        )
    return results
