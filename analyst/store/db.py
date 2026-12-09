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


def fetch_companies_and_documents(
    conn: psycopg.Connection[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch all company and document rows for query planning and document resolution."""
    with conn.cursor() as cur:
        cur.execute("SELECT slug, name, ticker FROM public.company ORDER BY slug")
        companies = list(cur.fetchall())
        cur.execute(
            """
            SELECT
                id::text AS id,
                company_slug,
                doc_name,
                doc_type,
                fiscal_year,
                fiscal_quarter,
                page_count
            FROM public.document
            ORDER BY doc_name
            """
        )
        documents = list(cur.fetchall())
    return companies, documents


def dense_search_chunks(
    conn: psycopg.Connection[dict[str, Any]],
    query_embedding: Sequence[float],
    *,
    top_k: int = 50,
    allowed_document_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Run pgvector cosine-distance search with optional document ID filtering."""
    if top_k < 1:
        return []
    if allowed_document_ids is not None and len(allowed_document_ids) == 0:
        return []

    vector_param = Vector(list(query_embedding))
    with conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        if allowed_document_ids is not None:
            cur.execute(
                """
                SELECT
                    c.id::text AS chunk_id,
                    c.document_id::text AS document_id,
                    d.doc_name,
                    p.page_number,
                    (c.embedding <=> %s::extensions.vector) AS distance
                FROM public.chunk c
                JOIN public.page p ON p.id = c.page_id
                JOIN public.document d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                  AND c.document_id = ANY(%s::uuid[])
                ORDER BY c.embedding <=> %s::extensions.vector ASC
                LIMIT %s
                """,
                (vector_param, list(allowed_document_ids), vector_param, top_k),
            )
        else:
            cur.execute(
                """
                SELECT
                    c.id::text AS chunk_id,
                    c.document_id::text AS document_id,
                    d.doc_name,
                    p.page_number,
                    (c.embedding <=> %s::extensions.vector) AS distance
                FROM public.chunk c
                JOIN public.page p ON p.id = c.page_id
                JOIN public.document d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                ORDER BY c.embedding <=> %s::extensions.vector ASC
                LIMIT %s
                """,
                (vector_param, vector_param, top_k),
            )
        rows = list(cur.fetchall())

    hits: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        distance = float(row["distance"])
        hits.append(
            {
                "chunk_id": str(row["chunk_id"]),
                "document_id": str(row["document_id"]),
                "doc_name": str(row["doc_name"]),
                "page_number": int(row["page_number"]),
                "distance": distance,
                "score": 1.0 - distance,
                "rank": idx,
            }
        )
    return hits


def fetch_chunks_by_ids(
    conn: psycopg.Connection[dict[str, Any]],
    chunk_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Hydrate chunk payloads with page numbers and document metadata keyed by chunk_id."""
    if not chunk_ids:
        return {}
    unique_ids = list(dict.fromkeys(str(cid) for cid in chunk_ids))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                c.id::text AS chunk_id,
                c.document_id::text AS document_id,
                d.doc_name,
                d.company_slug,
                d.doc_type,
                d.fiscal_year,
                d.fiscal_quarter,
                p.page_number,
                c.chunk_type,
                c.section_path,
                c.contextual_header,
                c.content,
                c.bboxes,
                c.token_count
            FROM public.chunk c
            JOIN public.page p ON p.id = c.page_id
            JOIN public.document d ON d.id = c.document_id
            WHERE c.id = ANY(%s::uuid[])
            """,
            (unique_ids,),
        )
        rows = cur.fetchall()
    return {str(row["chunk_id"]): dict(row) for row in rows}


def insert_eval_run(
    conn: psycopg.Connection[dict[str, Any]],
    *,
    config_name: str,
    config: dict[str, Any],
    git_sha: str | None,
    summary_metrics: dict[str, Any],
) -> UUID:
    """Insert an `eval_run` record and return its UUID."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO public.eval_run (config_name, config, git_sha, summary_metrics)
            VALUES (%s, %s, %s, %s)
            RETURNING id
            """,
            (config_name, Jsonb(config), git_sha, Jsonb(summary_metrics)),
        )
        row = cur.fetchone()
    return row["id"]


def insert_eval_results(
    conn: psycopg.Connection[dict[str, Any]],
    run_id: UUID,
    results: Sequence[dict[str, Any]],
) -> int:
    """Insert per-question `eval_result` rows for `run_id` and return inserted count."""
    if not results:
        return 0
    with conn.cursor() as cur:
        for res in results:
            cur.execute(
                """
                INSERT INTO public.eval_result (
                    run_id,
                    financebench_id,
                    predicted_answer,
                    correct,
                    page_recall_at_5,
                    citation_precision,
                    latency_ms,
                    cost_usd
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id, financebench_id) DO UPDATE
                SET predicted_answer = EXCLUDED.predicted_answer,
                    correct = EXCLUDED.correct,
                    page_recall_at_5 = EXCLUDED.page_recall_at_5,
                    citation_precision = EXCLUDED.citation_precision,
                    latency_ms = EXCLUDED.latency_ms,
                    cost_usd = EXCLUDED.cost_usd
                """,
                (
                    run_id,
                    res["financebench_id"],
                    res.get("predicted_answer"),
                    res.get("correct"),
                    res.get("page_recall_at_5"),
                    res.get("citation_precision"),
                    res.get("latency_ms"),
                    res.get("cost_usd"),
                ),
            )
    return len(results)


def _parse_uuid(raw_id: str) -> UUID | None:
    try:
        return UUID(str(raw_id))
    except (ValueError, TypeError):
        return None


def list_documents(
    conn: psycopg.Connection[dict[str, Any]],
    *,
    company: str | None = None,
    fiscal_year: int | None = None,
    doc_type: str | None = None,
) -> list[dict[str, Any]]:
    """List ingested documents with optional company, fiscal_year, and doc_type filters."""
    clauses: list[str] = []
    params: list[Any] = []

    if company:
        clauses.append("(LOWER(c.slug) = LOWER(%s) OR LOWER(c.name) = LOWER(%s))")
        params.extend([company.strip(), company.strip()])
    if fiscal_year is not None:
        clauses.append("d.fiscal_year = %s")
        params.append(fiscal_year)
    if doc_type:
        clauses.append("UPPER(d.doc_type) = UPPER(%s)")
        params.append(doc_type.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                d.id::text AS id,
                d.company_slug,
                c.name AS company_name,
                d.doc_name,
                d.doc_type,
                d.fiscal_year,
                d.fiscal_quarter,
                d.source,
                d.page_count,
                d.parse_tier,
                d.parsed_at
            FROM public.document d
            JOIN public.company c ON c.slug = d.company_slug
            {where_sql}
            ORDER BY c.name ASC, d.fiscal_year DESC NULLS LAST, d.doc_name ASC
            """,
            params,
        )
        return [dict(row) for row in cur.fetchall()]


def get_document_by_id(
    conn: psycopg.Connection[dict[str, Any]],
    document_id: str,
) -> dict[str, Any] | None:
    """Return a single document joined with company name, or None if missing/invalid UUID."""
    parsed_id = _parse_uuid(document_id)
    if parsed_id is None:
        return None
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                d.id::text AS id,
                d.company_slug,
                c.name AS company_name,
                d.doc_name,
                d.doc_type,
                d.fiscal_year,
                d.fiscal_quarter,
                d.source,
                d.page_count,
                d.pdf_path,
                d.parse_tier,
                d.parsed_at
            FROM public.document d
            JOIN public.company c ON c.slug = d.company_slug
            WHERE d.id = %s
            """,
            (parsed_id,),
        )
        row = cur.fetchone()
    return dict(row) if row is not None else None


def get_chunk_by_id(
    conn: psycopg.Connection[dict[str, Any]],
    chunk_id: str,
) -> dict[str, Any] | None:
    """Return one hydrated chunk with page number and document metadata, or None."""
    parsed_id = _parse_uuid(chunk_id)
    if parsed_id is None:
        return None
    rows = fetch_chunks_by_ids(conn, [str(parsed_id)])
    return rows.get(str(parsed_id))


def insert_query_log_and_citations(
    conn: psycopg.Connection[dict[str, Any]],
    *,
    question: str,
    plan: dict[str, Any] | None,
    answer: str,
    grounding: dict[str, Any],
    latency_ms: float,
    cost_usd: float,
    citations: Sequence[dict[str, Any]],
    calculations: Sequence[dict[str, Any]] = (),
    insufficient_evidence: bool = False,
) -> UUID:
    """Persist a query execution and its cited chunk ranks, returning `query_id`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO public.query_log (
                question,
                plan,
                answer,
                grounding,
                calculations,
                insufficient_evidence,
                latency_ms,
                cost_usd
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                question,
                Jsonb(plan) if plan is not None else None,
                answer,
                Jsonb(grounding),
                Jsonb(list(calculations)),
                bool(insufficient_evidence),
                latency_ms,
                cost_usd,
            ),
        )
        row = cur.fetchone()
        query_id: UUID = row["id"]

        for rank, cit in enumerate(citations, start=1):
            chunk_uuid = _parse_uuid(str(cit.get("chunk_id") or ""))
            if chunk_uuid is None:
                continue
            cur.execute(
                """
                INSERT INTO public.citation (query_id, chunk_id, rank)
                VALUES (%s, %s, %s)
                ON CONFLICT (query_id, chunk_id, rank) DO NOTHING
                """,
                (query_id, chunk_uuid, rank),
            )
    conn.commit()
    return query_id


def get_query_by_id(
    conn: psycopg.Connection[dict[str, Any]],
    query_id: str,
) -> dict[str, Any] | None:
    """Fetch a saved query and its ordered hydrated citations, or None if missing/invalid UUID."""
    parsed_id = _parse_uuid(query_id)
    if parsed_id is None:
        return None
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                id::text AS id,
                question,
                plan,
                answer,
                grounding,
                calculations,
                insufficient_evidence,
                latency_ms,
                cost_usd::float8 AS cost_usd,
                created_at
            FROM public.query_log
            WHERE id = %s
            """,
            (parsed_id,),
        )
        qrow = cur.fetchone()
        if qrow is None:
            return None

        cur.execute(
            """
            SELECT
                cit.rank,
                c.id::text AS chunk_id,
                c.document_id::text AS document_id,
                d.doc_name,
                p.page_number,
                c.bboxes,
                c.section_path,
                left(c.content, 300) AS snippet
            FROM public.citation cit
            JOIN public.chunk c ON c.id = cit.chunk_id
            JOIN public.page p ON p.id = c.page_id
            JOIN public.document d ON d.id = c.document_id
            WHERE cit.query_id = %s
            ORDER BY cit.rank ASC
            """,
            (parsed_id,),
        )
        cit_rows = cur.fetchall()

    result = dict(qrow)
    result["calculations"] = list(qrow.get("calculations") or [])
    result["insufficient_evidence"] = bool(qrow.get("insufficient_evidence") or False)
    result["citations"] = [
        {
            "id": f"c{int(c['rank'])}",
            "chunk_id": str(c["chunk_id"]),
            "document_id": str(c["document_id"]),
            "doc_name": str(c["doc_name"]),
            "page_number": int(c["page_number"]),
            "bboxes": list(c.get("bboxes") or []),
            "section_path": str(c.get("section_path") or ""),
            "snippet": str(c.get("snippet") or ""),
        }
        for c in cit_rows
    ]
    return result


def list_queries(
    conn: psycopg.Connection[dict[str, Any]],
    *,
    limit: int = 50,
    offset: int = 0,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """List saved query executions ordered newest-first, with optional search filter."""
    where_clauses: list[str] = []
    params: list[Any] = []
    cleaned_search = (search or "").strip()
    if cleaned_search:
        like_term = f"%{cleaned_search}%"
        where_clauses.append("(q.question ILIKE %s OR coalesce(q.answer, '') ILIKE %s)")
        params.extend([like_term, like_term])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    params.extend([limit, offset])

    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                q.id::text AS id,
                q.question,
                q.answer,
                q.grounding,
                q.insufficient_evidence,
                q.latency_ms,
                q.cost_usd::float8 AS cost_usd,
                q.created_at,
                count(cit.chunk_id)::int AS citation_count,
                coalesce(
                    array_agg(DISTINCT d.doc_name) FILTER (WHERE d.doc_name IS NOT NULL),
                    '{{}}'::text[]
                ) AS doc_names
            FROM public.query_log q
            LEFT JOIN public.citation cit ON cit.query_id = q.id
            LEFT JOIN public.chunk c ON c.id = cit.chunk_id
            LEFT JOIN public.document d ON d.id = c.document_id
            {where_sql}
            GROUP BY q.id
            ORDER BY q.created_at DESC
            LIMIT %s OFFSET %s
            """,
            params,
        )
        rows = cur.fetchall()

    items: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["citation_count"] = int(item.get("citation_count") or 0)
        item["doc_names"] = sorted(str(name) for name in (item.get("doc_names") or []) if name)
        item["insufficient_evidence"] = bool(item.get("insufficient_evidence") or False)
        items.append(item)
    return items


def delete_query_by_id(
    conn: psycopg.Connection[dict[str, Any]],
    query_id: str,
) -> bool:
    """Delete one saved query log entry (cascading citations); returns True if deleted."""
    parsed_id = _parse_uuid(query_id)
    if parsed_id is None:
        return False
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM public.query_log WHERE id = %s RETURNING id",
            (parsed_id,),
        )
        row = cur.fetchone()
    conn.commit()
    return row is not None


def clear_queries(conn: psycopg.Connection[dict[str, Any]]) -> int:
    """Delete all saved query log entries; returns number of rows removed."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM public.query_log")
        deleted = max(int(cur.rowcount or 0), 0)
    conn.commit()
    return deleted


def list_eval_runs(
    conn: psycopg.Connection[dict[str, Any]],
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List persisted evaluation runs with result counts, newest first."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                r.id::text AS id,
                r.config_name,
                r.config,
                r.git_sha,
                r.summary_metrics,
                r.created_at,
                count(res.id)::int AS result_count
            FROM public.eval_run r
            LEFT JOIN public.eval_result res ON res.run_id = r.id
            GROUP BY r.id, r.config_name, r.config, r.git_sha, r.summary_metrics, r.created_at
            ORDER BY r.created_at DESC
            LIMIT %s
            """,
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]


def get_eval_run_by_id(
    conn: psycopg.Connection[dict[str, Any]],
    run_id: str,
) -> dict[str, Any] | None:
    """Return an evaluation run and all its per-question results, or None."""
    parsed_id = _parse_uuid(run_id)
    if parsed_id is None:
        return None
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                id::text AS id,
                config_name,
                config,
                git_sha,
                summary_metrics,
                created_at
            FROM public.eval_run
            WHERE id = %s
            """,
            (parsed_id,),
        )
        run_row = cur.fetchone()
        if run_row is None:
            return None

        cur.execute(
            """
            SELECT
                id::text AS id,
                financebench_id,
                predicted_answer,
                correct,
                page_recall_at_5,
                citation_precision,
                latency_ms,
                cost_usd::float8 AS cost_usd,
                created_at
            FROM public.eval_result
            WHERE run_id = %s
            ORDER BY financebench_id ASC
            """,
            (parsed_id,),
        )
        results = [dict(row) for row in cur.fetchall()]

    out = dict(run_row)
    out["results"] = results
    return out


def delete_document_by_id(
    conn: psycopg.Connection[dict[str, Any]],
    document_id: str,
) -> dict[str, Any] | None:
    """Delete a document (cascading pages/chunks/citations) and orphan company, returning metadata."""
    parsed_id = _parse_uuid(document_id)
    if parsed_id is None:
        return None

    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM public.document
            WHERE id = %s
            RETURNING id::text AS id, company_slug, doc_name, pdf_path, parse_raw_path
            """,
            (parsed_id,),
        )
        deleted = cur.fetchone()
        if deleted is None:
            return None

        cur.execute(
            """
            DELETE FROM public.company c
            WHERE c.slug = %s
              AND NOT EXISTS (
                  SELECT 1 FROM public.document d WHERE d.company_slug = c.slug
              )
            """,
            (deleted["company_slug"],),
        )
    conn.commit()
    return dict(deleted)
