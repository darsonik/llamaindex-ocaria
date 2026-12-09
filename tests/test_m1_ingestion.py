"""Unit tests for M1 chunker, BM25 index, and SHA-256 deduplicated ingestion pipeline."""

import json
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import analyst.ingest.pipeline as pipeline_mod
from analyst.ingest.chunker import chunk_parse_result, normalize_bboxes, split_markdown_table
from analyst.ingest.financebench import DocumentMeta
from analyst.store.bm25_index import BM25Index


def test_chunk_parse_result_on_uber_earnings_fixture() -> None:
    raw_parse = json.loads(Path("output/uber-earnings.json").read_text(encoding="utf-8"))
    doc_meta = DocumentMeta(
        doc_name="UBER_2025Q1_EARNINGS",
        company_slug="uber",
        company_name="Uber",
        doc_type="EARNINGS",
        fiscal_year=2025,
        fiscal_quarter=1,
        pdf_path=Path("docs/uber-earnings.pdf"),
    )

    pages, chunks = chunk_parse_result(raw_parse, doc_meta)
    assert len(pages) == 3
    assert len(chunks) > 0

    chunk_types = {c.chunk_type for c in chunks}
    assert "text" in chunk_types
    assert "table" in chunk_types

    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.token_count > 0
        assert chunk.contextual_header.startswith(
            f"[Uber | FY2025Q1 | EARNINGS | p.{chunk.page_number} | "
        )
        assert chunk.section_path
        for box in chunk.bboxes:
            assert 0.0 <= box["x"] <= 1.0
            assert 0.0 <= box["y"] <= 1.0
            assert 0.0 < box["w"] <= 1.0
            assert 0.0 < box["h"] <= 1.0


def test_normalize_bboxes_handles_none_empty_single_and_list() -> None:
    assert normalize_bboxes(None, 1000.0, 1000.0) == []
    assert normalize_bboxes([], 1000.0, 1000.0) == []
    single = normalize_bboxes({"x": 100, "y": 200, "w": 300, "h": 400}, 1000.0, 1000.0)
    assert single == [{"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}]
    clamped = normalize_bboxes([{"x": -50, "y": 900, "w": 500, "h": 200}], 1000.0, 1000.0)
    assert clamped == [{"x": 0.0, "y": 0.9, "w": 0.5, "h": 0.1}]


def test_split_markdown_table_repeats_header_and_separator() -> None:
    header = "| Metric | FY2018 | FY2019 |\n| --- | --- | --- |"
    rows = [f"| Line Item {i} with some extra descriptive text | {i * 10} | {i * 20} |" for i in range(40)]
    table_md = "\n".join([header, *rows])

    pieces = split_markdown_table(table_md, max_tokens=150)
    assert len(pieces) >= 2
    for piece in pieces:
        lines = piece.splitlines()
        assert lines[0] == "| Metric | FY2018 | FY2019 |"
        assert lines[1] == "| --- | --- | --- |"
        assert len(lines) >= 3


def test_bm25_index_build_search_mask_and_roundtrip(tmp_path: Path) -> None:
    doc_a = str(uuid4())
    doc_b = str(uuid4())
    chunks = [
        {
            "chunk_id": str(uuid4()),
            "document_id": doc_a,
            "page_number": 53,
            "contextual_header": "[General Mills | FY2019 | 10-K | p.53 | Balance Sheet]",
            "content": "Accounts receivable and inventories used in cash conversion cycle.",
        },
        {
            "chunk_id": str(uuid4()),
            "document_id": doc_b,
            "page_number": 40,
            "contextual_header": "[Netflix | FY2015 | 10-K | p.40 | Streaming Revenue]",
            "content": "Domestic and international streaming revenue grew significantly.",
        },
    ]

    index = BM25Index.build(chunks)
    all_hits = index.search("cash conversion cycle inventories", top_k=5)
    assert len(all_hits) == 1
    assert all_hits[0]["document_id"] == doc_a
    assert all_hits[0]["page_number"] == 53

    masked_hits = index.search(
        "cash conversion cycle inventories",
        top_k=5,
        allowed_document_ids={doc_b},
    )
    assert masked_hits == []

    save_dir = tmp_path / "bm25"
    index.save_local(save_dir)
    loaded = BM25Index.load_local(save_dir)
    reloaded_hits = loaded.search("streaming revenue", top_k=5, allowed_document_ids={doc_b})
    assert len(reloaded_hits) == 1
    assert reloaded_hits[0]["document_id"] == doc_b


def test_ingest_document_skips_when_sha256_exists(monkeypatch, tmp_path: Path) -> None:
    pdf_file = tmp_path / "SAMPLE_2023_10K.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 sample")
    doc_meta = DocumentMeta(
        doc_name="SAMPLE_2023_10K",
        company_slug="sample",
        company_name="Sample Corp",
        doc_type="10-K",
        fiscal_year=2023,
        pdf_path=pdf_file,
    )

    existing_id = uuid4()
    monkeypatch.setattr(pipeline_mod, "compute_sha256", lambda _p: "deadbeef")
    monkeypatch.setattr(pipeline_mod, "count_pdf_pages", lambda _p: 12)
    monkeypatch.setattr(
        pipeline_mod,
        "get_document_by_sha256",
        lambda _conn, _sha: {"id": existing_id, "page_count": 12},
    )

    mock_conn = MagicMock()
    mock_storage = MagicMock()
    mock_fireworks = MagicMock()
    mock_parser = MagicMock()

    result = pipeline_mod.ingest_document(
        doc_meta,
        conn=mock_conn,
        storage=mock_storage,
        fireworks=mock_fireworks,
        parser=mock_parser,
    )

    assert result["status"] == "skipped"
    assert result["document_id"] == str(existing_id)
    mock_parser.parse.assert_not_called()
    mock_fireworks.embed_documents.assert_not_called()
    mock_storage.upload_pdf.assert_not_called()
