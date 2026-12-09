"""Unit tests for M4 FastAPI endpoints, SSE streaming, auth, and eval-judge isolation."""

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient

import analyst.api.main as api_main
from analyst.api.main import AppServices, create_app
from analyst.config import Settings
from analyst.generate import CalculationResult, CitedChunk, GeneratedAnswer, GroundingReport
from analyst.ingest.financebench import FinanceBenchEvidence, FinanceBenchQuestion
from analyst.retrieve import QueryPlan, RetrievedChunk


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if event_name:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _make_services(*, api_auth_token: str = "") -> AppServices:
    cfg = Settings(
        _env_file=None,
        fireworks_api_key="fw-test",
        fireworks_llm_model="accounts/fireworks/models/qwen4-max",
        supabase_url="https://example.supabase.co",
        supabase_service_role_key="sb-secret",
        supabase_db_url="postgresql://user:pass@localhost:5432/postgres",
        api_auth_token=api_auth_token,
    )
    mock_storage = MagicMock()
    mock_storage.create_signed_url.return_value = "https://signed.example.com/filing.pdf"
    mock_bm25 = MagicMock()
    mock_bm25.chunk_meta = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
    fb_q = FinanceBenchQuestion(
        financebench_id="financebench_id_00603",
        company="Ulta Beauty",
        doc_name="ULTABEAUTY_2023Q4_EARNINGS",
        question_type="novel-generated",
        question="What drove the increase in Ulta Beauty's merchandise inventories balance?",
        answer="Opening of 47 new stores.",
        evidence=[
            FinanceBenchEvidence(
                doc_name="ULTABEAUTY_2023Q4_EARNINGS",
                evidence_page_num=2,
            )
        ],
    )
    return AppServices(
        settings=cfg,
        fireworks=MagicMock(),
        storage=mock_storage,
        bm25_index=mock_bm25,
        financebench_questions={"financebench_id_00603": fb_q},
    )


def test_healthz_and_documents_endpoints(monkeypatch) -> None:
    services = _make_services()
    doc_id = str(uuid4())
    now = datetime.now(UTC)

    monkeypatch.setattr(
        api_main,
        "check_connection",
        lambda _s: {"database": "postgres", "version": "17", "document_count": 5},
    )
    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())

    captured_filters: dict = {}

    def _fake_list_docs(_conn, *, company=None, fiscal_year=None, doc_type=None):
        captured_filters.update(
            {"company": company, "fiscal_year": fiscal_year, "doc_type": doc_type}
        )
        return [
            {
                "id": doc_id,
                "company_slug": "generalmills",
                "company_name": "General Mills",
                "doc_name": "GENERALMILLS_2019_10K",
                "doc_type": "10-K",
                "fiscal_year": 2019,
                "fiscal_quarter": None,
                "source": "financebench",
                "page_count": 140,
                "parse_tier": "cost_effective",
                "parsed_at": now,
            }
        ]

    monkeypatch.setattr(api_main, "list_documents", _fake_list_docs)
    monkeypatch.setattr(
        api_main,
        "get_document_by_id",
        lambda _conn, did: (
            {"id": doc_id, "doc_name": "GENERALMILLS_2019_10K", "pdf_path": "pdfs/GM.pdf"}
            if did == doc_id
            else None
        ),
    )

    with TestClient(create_app(services_override=services)) as client:
        h = client.get("/healthz")
        assert h.status_code == 200
        assert h.json() == {
            "status": "ok",
            "database": "postgres",
            "document_count": 5,
            "bm25_loaded": True,
            "bm25_chunk_count": 2,
        }

        docs = client.get("/v1/documents?company=generalmills&fiscal_year=2019&doc_type=10-K")
        assert docs.status_code == 200
        assert len(docs.json()) == 1
        assert docs.json()[0]["doc_name"] == "GENERALMILLS_2019_10K"
        assert captured_filters == {
            "company": "generalmills",
            "fiscal_year": 2019,
            "doc_type": "10-K",
        }

        pdf = client.get(f"/v1/documents/{doc_id}/pdf")
        assert pdf.status_code == 200
        assert pdf.json()["url"] == "https://signed.example.com/filing.pdf"

        missing_pdf = client.get("/v1/documents/not-a-uuid/pdf")
        assert missing_pdf.status_code == 404


def test_chunks_queries_and_eval_endpoints(monkeypatch) -> None:
    services = _make_services()
    chunk_id = str(uuid4())
    doc_id = str(uuid4())
    query_id = str(uuid4())
    run_id = str(uuid4())
    now = datetime.now(UTC)

    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())
    monkeypatch.setattr(
        api_main,
        "get_chunk_by_id",
        lambda _conn, cid: (
            {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "doc_name": "ULTABEAUTY_2023Q4_EARNINGS",
                "company_slug": "ultabeauty",
                "doc_type": "EARNINGS",
                "fiscal_year": 2023,
                "fiscal_quarter": 4,
                "page_number": 3,
                "chunk_type": "text",
                "section_path": "Balance Sheet",
                "contextual_header": "[Ulta | FY2023Q4 | EARNINGS | p.3 | Balance Sheet]",
                "content": "Inventory increased due to 47 new stores.",
                "bboxes": [{"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.05}],
                "token_count": 12,
            }
            if cid == chunk_id
            else None
        ),
    )
    monkeypatch.setattr(
        api_main,
        "get_query_by_id",
        lambda _conn, qid: (
            {
                "id": query_id,
                "question": "Why did inventory increase?",
                "plan": {"resolution_stage": "company"},
                "answer": "Opening of 47 new stores [c1].",
                "grounding": {"numbers": 1, "grounded": 1, "valid": True},
                "latency_ms": 1500.0,
                "cost_usd": 0.002,
                "created_at": now,
                "citations": [
                    {
                        "id": "c1",
                        "chunk_id": chunk_id,
                        "document_id": doc_id,
                        "doc_name": "ULTABEAUTY_2023Q4_EARNINGS",
                        "page_number": 3,
                        "bboxes": [{"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.05}],
                        "section_path": "Balance Sheet",
                        "snippet": "Inventory increased due to 47 new stores.",
                    }
                ],
            }
            if qid == query_id
            else None
        ),
    )
    monkeypatch.setattr(
        api_main,
        "list_eval_runs",
        lambda _conn, limit=50: [
            {
                "id": run_id,
                "config_name": "m3_full__shared",
                "config": {"setting": "shared"},
                "git_sha": "abc1234",
                "summary_metrics": {"answer_accuracy": 0.8},
                "created_at": now,
                "result_count": 1,
            }
        ],
    )
    monkeypatch.setattr(
        api_main,
        "get_eval_run_by_id",
        lambda _conn, rid: (
            {
                "id": run_id,
                "config_name": "m3_full__shared",
                "config": {"setting": "shared"},
                "git_sha": "abc1234",
                "summary_metrics": {"answer_accuracy": 0.8},
                "created_at": now,
                "results": [
                    {
                        "id": str(uuid4()),
                        "financebench_id": "financebench_id_00603",
                        "predicted_answer": "47 new stores [c1].",
                        "correct": True,
                        "page_recall_at_5": 1.0,
                        "citation_precision": 1.0,
                        "latency_ms": 12000.0,
                        "cost_usd": 0.004,
                        "created_at": now,
                    }
                ],
            }
            if rid == run_id
            else None
        ),
    )

    with TestClient(create_app(services_override=services)) as client:
        c_res = client.get(f"/v1/chunks/{chunk_id}")
        assert c_res.status_code == 200
        assert c_res.json()["page_number"] == 3
        assert client.get("/v1/chunks/missing").status_code == 404

        q_res = client.get(f"/v1/queries/{query_id}")
        assert q_res.status_code == 200
        assert q_res.json()["citations"][0]["id"] == "c1"
        assert client.get("/v1/queries/missing").status_code == 404

        runs = client.get("/v1/eval/runs")
        assert runs.status_code == 200
        assert runs.json()[0]["result_count"] == 1

        detail = client.get(f"/v1/eval/runs/{run_id}")
        assert detail.status_code == 200
        item = detail.json()["results"][0]
        assert item["doc_name"] == "ULTABEAUTY_2023Q4_EARNINGS"
        assert item["gold_pages"] == [{"doc_name": "ULTABEAUTY_2023Q4_EARNINGS", "page_number": 3}]
        assert client.get("/v1/eval/runs/missing").status_code == 404


def test_ask_streams_sse_events_and_persists_query_log(monkeypatch) -> None:
    services = _make_services()
    doc_id = str(uuid4())
    chunk_id = str(uuid4())
    saved_query_id = uuid4()

    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())
    monkeypatch.setattr(
        api_main,
        "fetch_companies_and_documents",
        lambda _conn: (
            [{"slug": "ultabeauty", "name": "Ulta Beauty", "ticker": "ULTA"}],
            [
                {
                    "id": doc_id,
                    "company_slug": "ultabeauty",
                    "doc_name": "ULTABEAUTY_2023Q4_EARNINGS",
                    "doc_type": "EARNINGS",
                    "fiscal_year": 2023,
                    "fiscal_quarter": 4,
                }
            ],
        ),
    )
    monkeypatch.setattr(
        api_main,
        "plan_query",
        lambda _q, _fw: (
            QueryPlan(
                companies=["Ulta Beauty"],
                fiscal_years=[2023],
                doc_types=["EARNINGS"],
                sub_queries=["merchandise inventories"],
                needs_calculation=False,
            ),
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        ),
    )

    retrieved = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        doc_name="ULTABEAUTY_2023Q4_EARNINGS",
        company_slug="ultabeauty",
        doc_type="EARNINGS",
        fiscal_year=2023,
        fiscal_quarter=4,
        page_number=3,
        chunk_type="text",
        section_path="Balance Sheet",
        contextual_header="[Ulta Beauty | FY2023Q4 | EARNINGS | p.3 | Balance Sheet]",
        content="Merchandise inventories increased primarily due to 47 net new stores.",
        bboxes=[{"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.05}],
        token_count=15,
    )
    monkeypatch.setattr(api_main, "hybrid_retrieve", lambda *_args, **_kwargs: [retrieved])
    monkeypatch.setattr(api_main, "rerank_chunks", lambda *_args, **_kwargs: [retrieved])

    answer_text = "Ulta Beauty's merchandise inventories increased due to 47 new stores [c1]."
    monkeypatch.setattr(
        api_main,
        "generate_answer",
        lambda *_args, **_kwargs: GeneratedAnswer(
            answer=answer_text,
            citations=[
                CitedChunk(
                    id="c1",
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    doc_name="ULTABEAUTY_2023Q4_EARNINGS",
                    page_number=3,
                    bboxes=[{"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.05}],
                    section_path="Balance Sheet",
                    snippet=retrieved.content,
                )
            ],
            calculations=[CalculationResult(label="new_stores", expr="47", result=47.0)],
            grounding=GroundingReport(
                valid=True,
                cited_ids=["c1"],
                numbers_total=1,
                numbers_grounded=1,
                grounding_rate=1.0,
            ),
            insufficient_evidence=False,
            retried=False,
            usage={"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230},
            cost_usd=0.000207,
            latency_ms=420.0,
        ),
    )

    logged_calls: list[dict] = []

    def _fake_insert_query_log(_conn, **kwargs):
        logged_calls.append(kwargs)
        return saved_query_id

    monkeypatch.setattr(api_main, "insert_query_log_and_citations", _fake_insert_query_log)

    with TestClient(create_app(services_override=services)) as client:
        resp = client.post(
            "/v1/ask",
            json={"question": "What drove the increase in Ulta Beauty's inventories?"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

    events = _parse_sse(resp.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "plan"
    assert event_names[1] == "citations"
    assert event_names[-1] == "done"
    assert all(name == "token" for name in event_names[2:-1])

    streamed_text = "".join(payload["text"] for name, payload in events if name == "token")
    done_payload = events[-1][1]
    assert streamed_text == answer_text
    assert done_payload["answer"] == answer_text
    assert done_payload["query_id"] == str(saved_query_id)
    assert done_payload["grounding"]["numbers"] == 1
    assert done_payload["grounding"]["grounded"] == 1
    assert done_payload["calculations"][0]["result"] == 47.0
    assert len(logged_calls) == 1
    assert logged_calls[0]["citations"][0]["chunk_id"] == chunk_id


def test_auth_token_enforcement_and_no_judge_import(monkeypatch) -> None:
    services = _make_services(api_auth_token="secret-proxy-token")
    monkeypatch.setattr(
        api_main,
        "check_connection",
        lambda _s: {"database": "postgres", "version": "17", "document_count": 5},
    )
    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())
    monkeypatch.setattr(api_main, "list_documents", lambda _conn, **_kwargs: [])

    with TestClient(create_app(services_override=services)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/v1/documents").status_code == 401
        assert (
            client.get(
                "/v1/documents",
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/v1/documents",
                headers={"Authorization": "Bearer secret-proxy-token"},
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/v1/documents",
                headers={"X-API-Key": "secret-proxy-token"},
            ).status_code
            == 200
        )

    api_source = Path("analyst/api/main.py").read_text(encoding="utf-8")
    assert "eval.judge" not in api_source
    assert "judge_answer" not in api_source
    assert "judge_citations" not in api_source
