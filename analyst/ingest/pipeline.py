"""SHA-256-deduplicated FinanceBench ingestion pipeline (parse -> store -> chunk -> embed -> index)."""

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from analyst.config import Settings, get_settings
from analyst.ingest.chunker import ChunkDraft, ParsedPage, chunk_parse_result
from analyst.ingest.estimate import compute_sha256, count_pdf_pages, select_pilot_documents
from analyst.ingest.financebench import DocumentMeta, load_document_registry
from analyst.providers.fireworks import FireworksClient
from analyst.store.bm25_index import DEFAULT_BM25_REMOTE_PATH, BM25Index
from analyst.store.db import (
    delete_document_chunks,
    fetch_all_chunks_for_bm25,
    get_connection,
    get_document_by_sha256,
    insert_chunks,
    insert_document,
    insert_pages,
    upsert_company,
)
from analyst.store.storage import StorageClient
from cloud.parser.parsedoc import DocumentParser

DEFAULT_OUTPUT_OPTIONS: dict[str, Any] = {
    "markdown": {"tables": {"output_tables_as_markdown": True}},
}
DEFAULT_EXPAND: list[str] = ["markdown", "items"]


def _serialize_parse_result(result: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    if isinstance(result, dict):
        return result
    raise TypeError(f"Unsupported parse result type: {type(result)!r}")


def _prepare_chunk_rows(
    chunks: Sequence[ChunkDraft],
    embeddings: Sequence[Sequence[float]],
    page_id_map: dict[int, UUID],
) -> list[dict[str, Any]]:
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
        )
    rows: list[dict[str, Any]] = []
    for chunk, vector in zip(chunks, embeddings, strict=True):
        page_id = page_id_map.get(chunk.page_number)
        if page_id is None:
            raise KeyError(
                f"Missing persisted page row for page_number={chunk.page_number}"
            )
        rows.append(
            {
                "page_id": page_id,
                "chunk_index": chunk.chunk_index,
                "chunk_type": chunk.chunk_type,
                "section_path": chunk.section_path,
                "content": chunk.content,
                "contextual_header": chunk.contextual_header,
                "bboxes": chunk.bboxes,
                "embedding": list(vector),
                "token_count": chunk.token_count,
            }
        )
    return rows


def _ensure_page_rows(
    conn: psycopg.Connection[dict[str, Any]],
    document_id: UUID,
    pages: Sequence[ParsedPage],
) -> dict[int, UUID]:
    page_dicts = [
        {
            "page_number": page.page_number,
            "markdown": page.markdown,
            "width": page.width,
            "height": page.height,
        }
        for page in pages
    ]
    return insert_pages(conn, document_id, page_dicts)


def ingest_document(
    doc_meta: DocumentMeta,
    *,
    conn: psycopg.Connection[dict[str, Any]],
    storage: StorageClient,
    fireworks: FireworksClient,
    parser: DocumentParser,
    tier: str = "cost_effective",
    rechunk: bool = False,
) -> dict[str, Any]:
    """Ingest one document with SHA-256 deduplication and optional re-chunking from Storage."""
    sha256 = compute_sha256(doc_meta.pdf_path)
    page_count = count_pdf_pages(doc_meta.pdf_path)
    existing = get_document_by_sha256(conn, sha256)

    if existing is not None and not rechunk:
        return {
            "doc_name": doc_meta.doc_name,
            "status": "skipped",
            "document_id": str(existing["id"]),
            "page_count": int(existing["page_count"]),
            "chunk_count": 0,
        }

    if existing is not None and rechunk:
        parse_raw_path = existing.get("parse_raw_path")
        if not parse_raw_path:
            raise RuntimeError(
                f"Cannot rechunk {doc_meta.doc_name}: existing document has no parse_raw_path."
            )
        raw_parse = storage.download_parse_json_gz(str(parse_raw_path))
        pages, chunks = chunk_parse_result(raw_parse, doc_meta)
        embeddings = (
            fireworks.embed_documents([c.embedding_text for c in chunks], batch_size=32)
            if chunks
            else []
        )
        document_id = existing["id"]
        delete_document_chunks(conn, document_id)
        page_id_map = _ensure_page_rows(conn, document_id, pages)
        chunk_rows = _prepare_chunk_rows(chunks, embeddings, page_id_map)
        insert_chunks(conn, document_id, chunk_rows)
        conn.commit()
        return {
            "doc_name": doc_meta.doc_name,
            "status": "rechunked",
            "document_id": str(document_id),
            "page_count": int(existing["page_count"]),
            "chunk_count": len(chunk_rows),
        }

    # New document: upload PDF, parse, archive raw JSON immediately, chunk, embed, persist.
    upsert_company(
        conn,
        slug=doc_meta.company_slug,
        name=doc_meta.company_name,
    )
    pdf_remote_path = storage.upload_pdf(doc_meta.doc_name, doc_meta.pdf_path)

    parse_result = parser.parse(
        doc_meta.pdf_path,
        tier=tier,
        expand=DEFAULT_EXPAND,
        output_options=DEFAULT_OUTPUT_OPTIONS,
    )
    raw_parse = _serialize_parse_result(parse_result)
    parse_raw_path = storage.upload_parse_json_gz(doc_meta.doc_name, raw_parse)

    pages, chunks = chunk_parse_result(raw_parse, doc_meta)
    embeddings = (
        fireworks.embed_documents([c.embedding_text for c in chunks], batch_size=32)
        if chunks
        else []
    )

    document_id = insert_document(
        conn,
        company_slug=doc_meta.company_slug,
        doc_name=doc_meta.doc_name,
        doc_type=doc_meta.doc_type,
        fiscal_year=doc_meta.fiscal_year,
        fiscal_quarter=doc_meta.fiscal_quarter,
        source="financebench",
        sha256=sha256,
        page_count=page_count,
        pdf_path=pdf_remote_path,
        parse_raw_path=parse_raw_path,
        parse_tier=tier,
        parsed_at=datetime.now(UTC),
    )
    page_id_map = _ensure_page_rows(conn, document_id, pages)
    chunk_rows = _prepare_chunk_rows(chunks, embeddings, page_id_map)
    insert_chunks(conn, document_id, chunk_rows)
    conn.commit()

    return {
        "doc_name": doc_meta.doc_name,
        "status": "ingested",
        "document_id": str(document_id),
        "page_count": page_count,
        "chunk_count": len(chunk_rows),
    }


def rebuild_and_upload_bm25(
    conn: psycopg.Connection[dict[str, Any]],
    storage: StorageClient,
    *,
    local_dir: Path = Path("output/bm25s_index"),
    remote_path: str = DEFAULT_BM25_REMOTE_PATH,
) -> dict[str, Any]:
    """Rebuild the global `bm25s` index from Postgres chunks and upload it to Storage."""
    chunks = fetch_all_chunks_for_bm25(conn)
    if not chunks:
        return {"chunk_count": 0, "local_dir": str(local_dir), "remote_path": None}
    index = BM25Index.build(chunks)
    uploaded_path = index.upload_to_storage(storage, local_dir, remote_path=remote_path)
    return {
        "chunk_count": len(chunks),
        "local_dir": str(local_dir),
        "remote_path": uploaded_path,
    }


def resolve_pilot_doc_names(
    docs: Sequence[DocumentMeta],
    *,
    estimate_path: Path = Path("output/m0_cost_estimate.json"),
) -> list[str]:
    """Return the deterministic 5-document pilot `doc_name` list."""
    if estimate_path.is_file():
        report = json.loads(estimate_path.read_text(encoding="utf-8"))
        pilot_docs = (report.get("pilot") or {}).get("documents") or []
        if pilot_docs:
            return [str(d["doc_name"]) for d in pilot_docs]

    records = [
        {
            "doc_name": d.doc_name,
            "doc_type": d.doc_type,
            "page_count": count_pdf_pages(d.pdf_path),
        }
        for d in docs
    ]
    return [str(d["doc_name"]) for d in select_pilot_documents(records, count=5)]


def select_target_documents(
    *,
    pilot: bool = False,
    doc_names: Sequence[str] | None = None,
    all_docs: bool = False,
    settings: Settings | None = None,
) -> list[DocumentMeta]:
    """Resolve the requested subset of FinanceBench documents."""
    cfg = settings or get_settings()
    docs, missing = load_document_registry(cfg.financebench_dir)
    if missing:
        raise RuntimeError(f"Missing FinanceBench PDFs: {missing}")

    by_name = {d.doc_name: d for d in docs}
    if all_docs:
        return list(docs)

    if pilot:
        target_names = resolve_pilot_doc_names(docs)
    elif doc_names:
        target_names = list(doc_names)
    else:
        raise ValueError("Specify one of --pilot, --docs, or --all.")

    unknown = [name for name in target_names if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown doc_name(s): {unknown}")

    return [by_name[name] for name in target_names]


def run_pipeline(
    *,
    pilot: bool = False,
    doc_names: Sequence[str] | None = None,
    all_docs: bool = False,
    tier: str = "cost_effective",
    rechunk: bool = False,
    dry_run: bool = False,
    skip_bm25: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run the ingestion pipeline over the selected documents."""
    cfg = settings or get_settings()
    targets = select_target_documents(
        pilot=pilot,
        doc_names=doc_names,
        all_docs=all_docs,
        settings=cfg,
    )

    if dry_run:
        plan_items = [
            {
                "doc_name": d.doc_name,
                "doc_type": d.doc_type,
                "fiscal_year": d.fiscal_year,
                "fiscal_quarter": d.fiscal_quarter,
                "page_count": count_pdf_pages(d.pdf_path),
            }
            for d in targets
        ]
        return {
            "dry_run": True,
            "tier": tier,
            "document_count": len(plan_items),
            "total_pages": sum(item["page_count"] for item in plan_items),
            "documents": plan_items,
        }

    storage = StorageClient(cfg)
    fireworks = FireworksClient(cfg)
    parser = DocumentParser(
        api_key=cfg.llama_cloud_api or None,
        tier=tier,
        expand=DEFAULT_EXPAND,
        output_options=DEFAULT_OUTPUT_OPTIONS,
    )

    results: list[dict[str, Any]] = []
    with get_connection(cfg) as conn:
        for doc_meta in targets:
            print(f"[ingest] Processing {doc_meta.doc_name} ({doc_meta.doc_type})...", flush=True)
            res = ingest_document(
                doc_meta,
                conn=conn,
                storage=storage,
                fireworks=fireworks,
                parser=parser,
                tier=tier,
                rechunk=rechunk,
            )
            results.append(res)
            print(
                f"[ingest] {res['doc_name']}: status={res['status']} "
                f"pages={res['page_count']} chunks={res['chunk_count']}",
                flush=True,
            )

        bm25_info: dict[str, Any] | None = None
        if not skip_bm25:
            print("[ingest] Rebuilding global bm25s index...", flush=True)
            bm25_info = rebuild_and_upload_bm25(conn, storage)
            print(
                f"[ingest] BM25 index rebuilt ({bm25_info['chunk_count']} chunks) -> "
                f"{bm25_info['remote_path']}",
                flush=True,
            )

    return {
        "dry_run": False,
        "tier": tier,
        "results": results,
        "bm25": bm25_info,
    }


def main() -> None:
    """CLI entry point for FinanceBench ingestion."""
    arg_parser = argparse.ArgumentParser(description="FinanceBench document ingestion pipeline")
    scope = arg_parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--pilot", action="store_true", help="Ingest only the 5-document pilot set")
    scope.add_argument("--docs", nargs="+", help="Ingest specific doc_name(s)")
    scope.add_argument("--all", action="store_true", help="Ingest all 84 FinanceBench documents")

    arg_parser.add_argument(
        "--tier",
        default="cost_effective",
        choices=["fast", "cost_effective", "agentic", "agentic_plus"],
        help="LlamaCloud parsing tier (default: cost_effective)",
    )
    arg_parser.add_argument(
        "--rechunk",
        action="store_true",
        help="Re-chunk and re-embed already-parsed documents from stored raw JSON",
    )
    arg_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List target documents and page counts without calling external APIs",
    )
    arg_parser.add_argument(
        "--skip-bm25",
        action="store_true",
        help="Skip rebuilding and uploading the global bm25s index",
    )

    args = arg_parser.parse_args()
    summary = run_pipeline(
        pilot=args.pilot,
        doc_names=args.docs,
        all_docs=args.all,
        tier=args.tier,
        rechunk=args.rechunk,
        dry_run=args.dry_run,
        skip_bm25=args.skip_bm25,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
