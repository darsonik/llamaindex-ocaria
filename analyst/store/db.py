"""Postgres + pgvector persistence helpers via psycopg."""

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from analyst.config import Settings, get_settings


def get_connection(settings: Settings | None = None) -> psycopg.Connection[dict[str, Any]]:
    """Open a Postgres connection configured with `dict_row` and pgvector support."""
    cfg = settings or get_settings()
    if not cfg.supabase_db_url:
        raise ValueError("SUPABASE_DB_URL is not configured.")
    conn = psycopg.connect(cfg.supabase_db_url, row_factory=dict_row)
    register_vector(conn)
    return conn


def check_connection(settings: Settings | None = None) -> dict[str, Any]:
    """Verify live database connectivity and report database metadata + document count."""
    with get_connection(settings) as conn, conn.cursor() as cur:
        cur.execute("SELECT current_database() AS database, version() AS version")
        info = cur.fetchone()
        cur.execute("SELECT count(*)::int AS document_count FROM public.document")
        counts = cur.fetchone()
    return {
        "database": info["database"],
        "version": info["version"],
        "document_count": counts["document_count"],
    }


def upsert_company(
    conn: psycopg.Connection[dict[str, Any]],
    *,
    slug: str,
    name: str,
    ticker: str | None = None,
) -> str:
    """Insert or update a company record and return its slug."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO public.company (slug, name, ticker)
            VALUES (%s, %s, %s)
            ON CONFLICT (slug) DO UPDATE
            SET name = EXCLUDED.name,
                ticker = COALESCE(EXCLUDED.ticker, public.company.ticker)
            RETURNING slug
            """,
            (slug, name, ticker),
        )
        row = cur.fetchone()
    return str(row["slug"])


def get_document_by_sha256(
    conn: psycopg.Connection[dict[str, Any]],
    sha256: str,
) -> dict[str, Any] | None:
    """Return an existing document row matching `sha256`, or None."""
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM public.document WHERE sha256 = %s", (sha256,))
        return cur.fetchone()


def get_document_by_name(
    conn: psycopg.Connection[dict[str, Any]],
    doc_name: str,
) -> dict[str, Any] | None:
    """Return an existing document row matching `doc_name`, or None."""
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM public.document WHERE doc_name = %s", (doc_name,))
        return cur.fetchone()


def insert_document(
    conn: psycopg.Connection[dict[str, Any]],
    *,
    company_slug: str,
    doc_name: str,
    doc_type: str,
    fiscal_year: int | None,
    fiscal_quarter: int | None,
    source: str,
    sha256: str,
    page_count: int,
    pdf_path: str,
    parse_raw_path: str | None = None,
    parse_tier: str | None = None,
    parsed_at: datetime | None = None,
) -> UUID:
    """Insert a document row and return its generated UUID."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO public.document (
                company_slug,
                doc_name,
                doc_type,
                fiscal_year,
                fiscal_quarter,
                source,
                sha256,
                page_count,
                pdf_path,
                parse_raw_path,
                parse_tier,
                parsed_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                company_slug,
                doc_name,
                doc_type,
                fiscal_year,
                fiscal_quarter,
                source,
                sha256,
                page_count,
                pdf_path,
                parse_raw_path,
                parse_tier,
                parsed_at,
            ),
        )
        row = cur.fetchone()
    return row["id"]


def insert_pages(
    conn: psycopg.Connection[dict[str, Any]],
    document_id: UUID,
    pages: Sequence[dict[str, Any]],
) -> dict[int, UUID]:
    """Insert page rows for `document_id` and return a `{page_number: page_id}` mapping."""
    if not pages:
        return {}
    page_map: dict[int, UUID] = {}
    with conn.cursor() as cur:
        for page in pages:
            cur.execute(
                """
                INSERT INTO public.page (document_id, page_number, markdown, width, height)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (document_id, page_number) DO UPDATE
                SET markdown = EXCLUDED.markdown,
                    width = EXCLUDED.width,
                    height = EXCLUDED.height
                RETURNING id, page_number
                """,
                (
                    document_id,
                    page["page_number"],
                    page.get("markdown", ""),
                    page.get("width"),
                    page.get("height"),
                ),
            )
            row = cur.fetchone()
            page_map[int(row["page_number"])] = row["id"]
    return page_map


def insert_chunks(
    conn: psycopg.Connection[dict[str, Any]],
    document_id: UUID,
    chunks: Sequence[dict[str, Any]],
) -> list[UUID]:
    """Insert chunk rows (including optional 1024-dim embeddings) and return their UUIDs."""
    if not chunks:
        return []
    chunk_ids: list[UUID] = []
    with conn.cursor() as cur:
        for idx, chunk in enumerate(chunks):
            raw_embedding = chunk.get("embedding")
            embedding = Vector(raw_embedding) if raw_embedding is not None else None
            cur.execute(
                """
                INSERT INTO public.chunk (
                    page_id,
                    document_id,
                    chunk_index,
                    chunk_type,
                    section_path,
                    content,
                    contextual_header,
                    bboxes,
                    embedding,
                    token_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    chunk["page_id"],
                    document_id,
                    chunk.get("chunk_index", idx),
                    chunk["chunk_type"],
                    chunk.get("section_path", ""),
                    chunk["content"],
                    chunk.get("contextual_header", ""),
                    Jsonb(chunk.get("bboxes", [])),
                    embedding,
                    chunk.get("token_count", 0),
                ),
            )
            row = cur.fetchone()
            chunk_ids.append(row["id"])
    return chunk_ids


def delete_document_chunks(
    conn: psycopg.Connection[dict[str, Any]],
    document_id: UUID,
) -> int:
    """Delete all existing chunks for `document_id` (used for re-chunking) and return count."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM public.chunk WHERE document_id = %s", (document_id,))
        return cur.rowcount


def fetch_all_chunks_for_bm25(
    conn: psycopg.Connection[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fetch all chunks joined with page numbers in deterministic order for BM25 indexing."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                c.id::text AS chunk_id,
                c.document_id::text AS document_id,
                p.page_number,
                c.contextual_header,
                c.content
            FROM public.chunk c
            JOIN public.page p ON p.id = c.page_id
            ORDER BY c.document_id, p.page_number, c.chunk_index
            """
        )
        return list(cur.fetchall())
