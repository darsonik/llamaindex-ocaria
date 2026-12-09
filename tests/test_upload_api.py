"""Unit tests for user-uploaded PDF ingestion, delete endpoints, and empty-corpus /v1/ask."""

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient

import analyst.api.main as api_main
from analyst.api.main import AppServices, create_app
from analyst.config import Settings
from analyst.ingest.pipeline import build_upload_document_meta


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


def _make_services() -> AppServices:
    cfg = Settings(
        _env_file=None,
        llama_cloud_api="llx-test",
        fireworks_api_key="fw-test",
        fireworks_llm_model="accounts/fireworks/models/qwen4-max",
        supabase_url="https://example.supabase.co",
        supabase_service_role_key="sb-secret",
        supabase_db_url="postgresql://user:pass@localhost:5432/postgres",
    )
    return AppServices(
        settings=cfg,
        fireworks=MagicMock(),
        storage=MagicMock(),
        bm25_index=None,
        parser=MagicMock(),
    )


def test_build_upload_document_meta_inference_override_and_collision(tmp_path: Path) -> None:
    pdf_path = tmp_path / "dummy.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    # Inference from filename
    meta1 = build_upload_document_meta(
        "uber_Q1_2025_earnings.pdf",
        pdf_path,
        sha256="abcdef1234567890",
        existing_doc_names=set(),
    )
    assert meta1.doc_name == "uber_Q1_2025_earnings"
    assert meta1.company_name == "Uber"
    assert meta1.company_slug == "uber"
    assert meta1.doc_type == "EARNINGS"
    assert meta1.fiscal_year == 2025
    assert meta1.fiscal_quarter == 1

    # Explicit overrides & collision suffixing
    meta2 = build_upload_document_meta(
        "annual report.pdf",
        pdf_path,
        sha256="1234567890abcdef",
        existing_doc_names={"annual_report"},
        company_name="Acme Corp",
        doc_type="10K",
        fiscal_year=2024,
        fiscal_quarter=None,
    )
    assert meta2.doc_name == "annual_report_12345678"
    assert meta2.company_name == "Acme Corp"
    assert meta2.company_slug == "acme-corp"
    assert meta2.doc_type == "10-K"
    assert meta2.fiscal_year == 2024


def test_upload_document_endpoint_ingests_dedups_and_rejects_invalid(monkeypatch) -> None:
    services = _make_services()
    doc_id = str(uuid4())
    now = datetime.now(UTC)

    sample_doc = {
        "id": doc_id,
        "company_slug": "acme-corp",
        "company_name": "Acme Corp",
        "doc_name": "acme_2025_report",
        "doc_type": "OTHER",
        "fiscal_year": 2025,
        "fiscal_quarter": None,
        "source": "upload",
        "page_count": 3,
        "parse_tier": "cost_effective",
        "parsed_at": now,
    }

    calls = {"count": 0}

    def _fake_ingest_uploaded_pdf(pdf_path, filename, **_kwargs):
        calls["count"] += 1
        assert pdf_path.is_file()
        assert filename == "acme_2025_report.pdf"
        if calls["count"] == 1:
            return {"status": "ingested", "document": sample_doc, "chunk_count": 9}
        return {"status": "skipped", "document": sample_doc, "chunk_count": 0}

    refreshed_bm25 = MagicMock()
    refreshed_bm25.chunk_meta = [{"chunk_id": f"c{i}"} for i in range(9)]

    monkeypatch.setattr(api_main, "ingest_uploaded_pdf", _fake_ingest_uploaded_pdf)
    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())
    monkeypatch.setattr(
        api_main,
        "build_and_upload_bm25_index",
        lambda *_args, **_kwargs: (refreshed_bm25, {"chunk_count": 9}),
    )

    with TestClient(create_app(services_override=services)) as client:
        # Reject non-PDF extension
        bad_ext = client.post(
            "/v1/documents/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        # Reject invalid PDF magic header
        bad_magic = client.post(
            "/v1/documents/upload",
            files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
        )
        assert bad_magic.status_code == 400

        # Valid upload -> ingested & BM25 refreshed
        ok = client.post(
            "/v1/documents/upload",
            files={"file": ("acme_2025_report.pdf", b"%PDF-1.4\n...", "application/pdf")},
            data={"company_name": "Acme Corp", "doc_type": "OTHER", "fiscal_year": "2025"},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["status"] == "ingested"
        assert body["chunk_count"] == 9
        assert body["bm25_chunk_count"] == 9
        assert body["document"]["source"] == "upload"
        assert services.bm25_index is refreshed_bm25

        # Duplicate upload -> skipped without rebuilding BM25
        dup = client.post(
            "/v1/documents/upload",
            files={"file": ("acme_2025_report.pdf", b"%PDF-1.4\n...", "application/pdf")},
        )
        assert dup.status_code == 200
        assert dup.json()["status"] == "skipped"
        assert dup.json()["chunk_count"] == 0


def test_delete_document_and_empty_corpus_ask(monkeypatch) -> None:
    services = _make_services()
    doc_id = str(uuid4())

    monkeypatch.setattr(api_main, "get_connection", lambda _s: MagicMock())
    monkeypatch.setattr(
        api_main,
        "delete_document_by_id",
        lambda _conn, did: (
            {
                "id": doc_id,
                "company_slug": "acme-corp",
                "doc_name": "acme_2025_report",
                "pdf_path": "pdfs/acme_2025_report.pdf",
                "parse_raw_path": "parses/acme_2025_report.json.gz",
            }
            if did == doc_id
            else None
        ),
    )
    monkeypatch.setattr(
        api_main,
        "build_and_upload_bm25_index",
        lambda *_args, **_kwargs: (None, {"chunk_count": 0}),
    )
    monkeypatch.setattr(api_main, "list_documents", lambda _conn, **_kwargs: [])
    monkeypatch.setattr(api_main, "fetch_companies_and_documents", lambda _conn: ([], []))

    with TestClient(create_app(services_override=services)) as client:
        missing = client.delete("/v1/documents/not-found")
        assert missing.status_code == 404

        deleted = client.delete(f"/v1/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json() == {
            "deleted_id": doc_id,
            "doc_name": "acme_2025_report",
            "remaining_documents": 0,
            "bm25_chunk_count": 0,
        }
        services.storage.remove_paths.assert_called_once_with(
            ["pdfs/acme_2025_report.pdf", "parses/acme_2025_report.json.gz"]
        )

        # Empty corpus /v1/ask short-circuits cleanly without calling Fireworks
        ask_res = client.post("/v1/ask", json={"question": "What was revenue?"})
        assert ask_res.status_code == 200
        events = _parse_sse(ask_res.text)
        assert [e[0] for e in events] == ["plan", "citations", "token", "done"]
        done = events[-1][1]
        assert done["insufficient_evidence"] is True
        assert "Upload a PDF document first" in done["answer"]
        services.fireworks.chat_json.assert_not_called()
