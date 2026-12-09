"""Unit tests for query history endpoints and persistence wiring."""

from datetime import UTC, datetime
from unittest.mock import MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient

import analyst.api.main as api_main
from analyst.api.main import AppServices, create_app
from analyst.config import Settings
from analyst.generate import CalculationResult, CitedChunk, GeneratedAnswer, GroundingReport
from analyst.retrieve import QueryPlan, RetrievedChunk


def _make_services() -> AppServices:
    cfg = Settings(
        _env_file=None,
        fireworks_api_key="fw-test",
        fireworks_llm_model="accounts/fireworks/models/qwen4-max",
        supabase_url="https://example.supabase.co",
        supabase_service_role_key="sb-secret",
        supabase_db_url="postgresql://user:pass@localhost:5432/postgres",
    )
    mock_bm25 = MagicMock()
    mock_bm25.chunk_meta = [{"chunk_id": "c1"}]
    return AppServices(
        settings=cfg,
        fireworks=MagicMock(),
        storage=MagicMock(),
        bm25_index=mock_bm25,
    )


def test_list_get_and_delete_queries_endpoints(monkeypatch) -> None:
    services = _make_services()
    qid = str(uuid4())
    doc_id = str(uuid4())
    chunk_id = str(uuid4())
    now = datetime.now(UTC)

    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())

    captured_list_args: dict = {}

    def _fake_list_queries(_conn, *, limit=50, offset=0, search=None):
        captured_list_args.update({"limit": limit, "offset": offset, "search": search})
        return [
            {
                "id": qid,
                "question": "What was Netflix's 2015 revenue?",
                "answer": "Revenue was $6.78 billion [c1].",
                "grounding": {"numbers": 1, "grounded": 1, "valid": True},
                "insufficient_evidence": False,
                "latency_ms": 1120.0,
                "cost_usd": 0.0012,
                "created_at": now,
                "citation_count": 1,
                "doc_names": ["NETFLIX_2015_10K"],
            }
        ]

    monkeypatch.setattr(api_main, "list_queries", _fake_list_queries)
    monkeypatch.setattr(
        api_main,
        "get_query_by_id",
        lambda _conn, target_id: (
            {
                "id": qid,
                "question": "What was Netflix's 2015 revenue?",
                "plan": {"resolution_stage": "company"},
                "answer": "Revenue was $6.78 billion [c1].",
                "grounding": {"numbers": 1, "grounded": 1, "valid": True},
                "calculations": [
                    {
                        "label": "revenue_b",
                        "expr": "6779.5 / 1000",
                        "result": 6.7795,
                        "error": None,
                        "description": "Convert millions to billions",
                    }
                ],
                "insufficient_evidence": False,
                "latency_ms": 1120.0,
                "cost_usd": 0.0012,
                "created_at": now,
                "citations": [
                    {
                        "id": "c1",
                        "chunk_id": chunk_id,
                        "document_id": doc_id,
                        "doc_name": "NETFLIX_2015_10K",
                        "page_number": 42,
                        "bboxes": [{"x": 0.1, "y": 0.2, "w": 0.6, "h": 0.05}],
                        "section_path": "Income Statement",
                        "snippet": "Total revenues $6,779,511 thousand.",
                    }
                ],
            }
            if target_id == qid
            else None
        ),
    )
    monkeypatch.setattr(
        api_main,
        "delete_query_by_id",
        lambda _conn, target_id: target_id == qid,
    )
    monkeypatch.setattr(api_main, "clear_queries", lambda _conn: 3)

    with TestClient(create_app(services_override=services)) as client:
        list_res = client.get("/v1/queries?limit=25&offset=5&search=Netflix")
        assert list_res.status_code == 200
        assert captured_list_args == {"limit": 25, "offset": 5, "search": "Netflix"}
        rows = list_res.json()
        assert len(rows) == 1
        assert rows[0]["id"] == qid
        assert rows[0]["citation_count"] == 1
        assert rows[0]["doc_names"] == ["NETFLIX_2015_10K"]

        get_res = client.get(f"/v1/queries/{qid}")
        assert get_res.status_code == 200
        saved = get_res.json()
        assert saved["calculations"][0]["label"] == "revenue_b"
        assert saved["calculations"][0]["result"] == 6.7795
        assert saved["insufficient_evidence"] is False
        assert saved["citations"][0]["id"] == "c1"

        del_res = client.delete(f"/v1/queries/{qid}")
        assert del_res.status_code == 200
        assert del_res.json() == {"deleted_id": qid}

        del_missing = client.delete(f"/v1/queries/{uuid4()}")
        assert del_missing.status_code == 404

        clear_res = client.delete("/v1/queries")
        assert clear_res.status_code == 200
        assert clear_res.json() == {"deleted_count": 3}


def test_ask_persists_calculations_and_insufficient_evidence(monkeypatch) -> None:
    services = _make_services()
    doc_id = str(uuid4())
    chunk_id = str(uuid4())
    saved_query_id = uuid4()

    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())
    monkeypatch.setattr(
        api_main,
        "fetch_companies_and_documents",
        lambda _conn: (
            [{"slug": "bestbuy", "name": "Best Buy", "ticker": "BBY"}],
            [
                {
                    "id": doc_id,
                    "company_slug": "bestbuy",
                    "doc_name": "BESTBUY_2024Q2_10Q",
                    "doc_type": "10-Q",
                    "fiscal_year": 2024,
                    "fiscal_quarter": 2,
                }
            ],
        ),
    )
    monkeypatch.setattr(
        api_main,
        "plan_query",
        lambda _q, _fw: (
            QueryPlan(
                companies=["Best Buy"],
                fiscal_years=[2024],
                doc_types=["10-Q"],
                sub_queries=["revenue margin"],
                needs_calculation=True,
            ),
            {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
        ),
    )

    retrieved = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        doc_name="BESTBUY_2024Q2_10Q",
        company_slug="bestbuy",
        doc_type="10-Q",
        fiscal_year=2024,
        fiscal_quarter=2,
        page_number=4,
        chunk_type="table",
        section_path="Results of Operations",
        contextual_header="[Best Buy | FY2024Q2 | 10-Q | p.4]",
        content="Revenue $9,583 million; Gross profit $2,224 million.",
        bboxes=[{"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.05}],
        token_count=12,
    )
    monkeypatch.setattr(api_main, "hybrid_retrieve", lambda *_args, **_kwargs: [retrieved])
    monkeypatch.setattr(api_main, "rerank_chunks", lambda *_args, **_kwargs: [retrieved])
    monkeypatch.setattr(
        api_main,
        "generate_answer",
        lambda *_args, **_kwargs: GeneratedAnswer(
            answer="Gross margin was 23.21% [c1].",
            citations=[
                CitedChunk(
                    id="c1",
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    doc_name="BESTBUY_2024Q2_10Q",
                    page_number=4,
                    bboxes=[{"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.05}],
                    section_path="Results of Operations",
                    snippet=retrieved.content,
                )
            ],
            calculations=[
                CalculationResult(
                    label="gross_margin_pct",
                    expr="2224 / 9583 * 100",
                    result=23.2078,
                )
            ],
            grounding=GroundingReport(
                valid=True,
                cited_ids=["c1"],
                numbers_total=1,
                numbers_grounded=1,
                grounding_rate=1.0,
            ),
            insufficient_evidence=False,
            retried=False,
            usage={"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            cost_usd=0.0001,
            latency_ms=300.0,
        ),
    )

    logged_calls: list[dict] = []

    def _fake_insert(_conn, **kwargs):
        logged_calls.append(kwargs)
        return saved_query_id

    monkeypatch.setattr(api_main, "insert_query_log_and_citations", _fake_insert)

    with TestClient(create_app(services_override=services)) as client:
        resp = client.post(
            "/v1/ask",
            json={"question": "What was Best Buy's gross margin in Q2 FY2024?"},
        )
        assert resp.status_code == 200

    assert len(logged_calls) == 1
    assert logged_calls[0]["insufficient_evidence"] is False
    assert logged_calls[0]["calculations"][0]["label"] == "gross_margin_pct"
    assert logged_calls[0]["calculations"][0]["result"] == 23.2078
