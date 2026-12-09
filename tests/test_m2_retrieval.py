"""Unit tests for M2 query planner resolution, RRF fusion, reranking, and eval metrics."""

from unittest.mock import MagicMock

import pytest

from analyst.ingest.financebench import FinanceBenchEvidence
from analyst.providers.fireworks import RerankResult
from analyst.retrieve.hybrid import RetrievedChunk, reciprocal_rank_fusion
from analyst.retrieve.planner import QueryPlan, resolve_candidate_documents
from analyst.retrieve.rerank import rerank_chunks
from eval.metrics import aggregate_retrieval_metrics, compute_doc_resolution, compute_page_metrics


def _sample_companies_and_docs() -> tuple[list[dict], list[dict]]:
    companies = [
        {"slug": "bestbuy", "name": "Best Buy", "ticker": "BBY"},
        {"slug": "generalmills", "name": "General Mills", "ticker": "GIS"},
        {"slug": "ultabeauty", "name": "Ulta Beauty", "ticker": "ULTA"},
    ]
    documents = [
        {
            "id": "doc-bby-10q",
            "company_slug": "bestbuy",
            "doc_name": "BESTBUY_2024Q2_10Q",
            "doc_type": "10-Q",
            "fiscal_year": 2024,
            "fiscal_quarter": 2,
        },
        {
            "id": "doc-gis-10k",
            "company_slug": "generalmills",
            "doc_name": "GENERALMILLS_2019_10K",
            "doc_type": "10-K",
            "fiscal_year": 2019,
            "fiscal_quarter": None,
        },
        {
            "id": "doc-ulta-ern",
            "company_slug": "ultabeauty",
            "doc_name": "ULTABEAUTY_2023Q4_EARNINGS",
            "doc_type": "EARNINGS",
            "fiscal_year": 2023,
            "fiscal_quarter": 4,
        },
    ]
    return companies, documents


def test_resolve_candidate_documents_staged_fallbacks() -> None:
    companies, docs = _sample_companies_and_docs()

    # Exact company + year + type
    res1 = resolve_candidate_documents(
        QueryPlan(
            companies=["Best Buy Co., Inc."],
            fiscal_years=[2024],
            doc_types=["10-Q"],
            sub_queries=["cash equivalents"],
        ),
        companies,
        docs,
    )
    assert res1.resolution_stage == "company+year+type"
    assert not res1.used_fallback
    assert res1.candidate_doc_names == ["BESTBUY_2024Q2_10Q"]

    # Year matches, type misses -> falls back to company+year
    res2 = resolve_candidate_documents(
        QueryPlan(
            companies=["General Mills"],
            fiscal_years=[2019],
            doc_types=["10-Q"],
            sub_queries=["inventory"],
        ),
        companies,
        docs,
    )
    assert res2.resolution_stage == "company+year"
    assert res2.candidate_doc_names == ["GENERALMILLS_2019_10K"]

    # Fuzzy company name, wrong year, matching type -> company+type
    res3 = resolve_candidate_documents(
        QueryPlan(
            companies=["Ulta"],
            fiscal_years=[2021],
            doc_types=["EARNINGS"],
            sub_queries=["inventories"],
        ),
        companies,
        docs,
    )
    assert res3.resolution_stage == "company+type"
    assert res3.candidate_doc_names == ["ULTABEAUTY_2023Q4_EARNINGS"]

    # Wrong year and no type -> company
    res4 = resolve_candidate_documents(
        QueryPlan(
            companies=["General Mills"],
            fiscal_years=[2015],
            doc_types=None,
            sub_queries=["revenue"],
        ),
        companies,
        docs,
    )
    assert res4.resolution_stage == "company"
    assert res4.candidate_doc_names == ["GENERALMILLS_2019_10K"]

    # No company named -> whole_corpus_fallback
    res5 = resolve_candidate_documents(
        QueryPlan(companies=[], fiscal_years=[2024], sub_queries=["board nominees"]),
        companies,
        docs,
    )
    assert res5.used_fallback
    assert res5.resolution_stage == "whole_corpus_fallback"
    assert res5.candidate_document_ids == []
    assert len(res5.candidate_doc_names) == 3


def test_reciprocal_rank_fusion_exact_scores_and_ranks() -> None:
    bm25_hits = [
        {"chunk_id": "c1", "rank": 1},
        {"chunk_id": "c2", "rank": 2},
    ]
    dense_hits = [
        {"chunk_id": "c2", "rank": 1},
        {"chunk_id": "c3", "rank": 2},
    ]

    fused = reciprocal_rank_fusion([("bm25", bm25_hits), ("dense", dense_hits)], k=60)
    assert [item["chunk_id"] for item in fused] == ["c2", "c1", "c3"]
    assert fused[0]["rrf_score"] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[0]["bm25_rank"] == 2
    assert fused[0]["dense_rank"] == 1
    assert fused[1]["bm25_rank"] == 1
    assert fused[1]["dense_rank"] is None


def test_rerank_chunks_uses_rerank_text_and_orders_descending() -> None:
    c1 = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        doc_name="DOC_1",
        company_slug="comp",
        doc_type="10-K",
        page_number=10,
        chunk_type="text",
        contextual_header="[Comp | FY2019 | 10-K | p.10 | Intro]",
        content="General overview.",
    )
    c2 = RetrievedChunk(
        chunk_id="c2",
        document_id="d1",
        doc_name="DOC_1",
        company_slug="comp",
        doc_type="10-K",
        page_number=53,
        chunk_type="table",
        contextual_header="[Comp | FY2019 | 10-K | p.53 | Income Statement]",
        content="COGS: 10,000",
    )

    mock_fw = MagicMock()
    mock_fw.rerank.return_value = [
        RerankResult(index=1, relevance_score=0.92),
        RerankResult(index=0, relevance_score=0.14),
    ]

    reranked = rerank_chunks("What is COGS?", [c1, c2], mock_fw, top_n=2)
    assert [c.chunk_id for c in reranked] == ["c2", "c1"]
    assert reranked[0].rerank_score == pytest.approx(0.92)
    mock_fw.rerank.assert_called_once_with(
        "What is COGS?",
        [c1.rerank_text, c2.rerank_text],
        top_n=2,
    )


def test_eval_metrics_multipage_recall_mrr_and_aggregation() -> None:
    ev1 = FinanceBenchEvidence(doc_name="GENERALMILLS_2019_10K", evidence_page_num=52)
    ev2 = FinanceBenchEvidence(doc_name="GENERALMILLS_2019_10K", evidence_page_num=54)
    gold_pages = [(ev1.doc_name, ev1.page_number_1based), (ev2.doc_name, ev2.page_number_1based)]
    assert gold_pages == [("GENERALMILLS_2019_10K", 53), ("GENERALMILLS_2019_10K", 55)]

    chunks = [
        RetrievedChunk(
            chunk_id="a",
            document_id="d",
            doc_name="GENERALMILLS_2019_10K",
            company_slug="generalmills",
            doc_type="10-K",
            page_number=10,
            chunk_type="text",
            content="noise",
        ),
        RetrievedChunk(
            chunk_id="b",
            document_id="d",
            doc_name="GENERALMILLS_2019_10K",
            company_slug="generalmills",
            doc_type="10-K",
            page_number=53,
            chunk_type="table",
            content="income",
        ),
        RetrievedChunk(
            chunk_id="c",
            document_id="d",
            doc_name="GENERALMILLS_2019_10K",
            company_slug="generalmills",
            doc_type="10-K",
            page_number=55,
            chunk_type="table",
            content="balance",
        ),
    ]

    m = compute_page_metrics(chunks, gold_pages, ks=(1, 3, 5))
    assert m["recall_at_1"] == 0.0
    assert m["hit_at_1"] == 0.0
    assert m["recall_at_3"] == 1.0
    assert m["recall_at_5"] == 1.0
    assert m["mrr"] == pytest.approx(0.5)

    doc_res = compute_doc_resolution(["GENERALMILLS_2019_10K"], "GENERALMILLS_2019_10K", used_fallback=False)
    assert doc_res == {"doc_resolved_includes_gold": True, "doc_resolved_narrow": True}

    summary = aggregate_retrieval_metrics(
        [
            {"question_type": "metrics-generated", "latency_ms": 100.0, **doc_res, **m, "recall_at_8": 1.0, "hit_at_5": 1.0},
            {"question_type": "novel-generated", "latency_ms": 200.0, "doc_resolved_includes_gold": True, "doc_resolved_narrow": False, "recall_at_1": 1.0, "recall_at_3": 1.0, "recall_at_5": 1.0, "recall_at_8": 1.0, "hit_at_5": 1.0, "mrr": 1.0},
        ]
    )
    assert summary["question_count"] == 2
    assert summary["narrow_doc_resolution_rate"] == pytest.approx(0.5)
    assert summary["recall_at_5"] == pytest.approx(1.0)
    assert set(summary["by_question_type"].keys()) == {"metrics-generated", "novel-generated"}
