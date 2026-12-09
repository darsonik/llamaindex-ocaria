"""FastAPI application with SSE streaming `/v1/ask` and filing/eval endpoints."""

import asyncio
import hmac
import json
import logging
import tempfile
import time
import zipfile
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from analyst.api.schemas import (
    AskFilters,
    AskRequest,
    ChunkResponse,
    ClearHistoryResponse,
    DeleteDocumentResponse,
    DeleteQueryResponse,
    DocumentItem,
    EvalResultItem,
    EvalRunDetail,
    EvalRunSummary,
    HealthResponse,
    QueryHistoryItem,
    QueryResponse,
    SignedPdfResponse,
    UploadDocumentResponse,
)
from analyst.config import Settings, get_settings
from analyst.generate import estimate_cost_usd, generate_answer
from analyst.ingest.financebench import FinanceBenchQuestion, load_questions
from analyst.ingest.pipeline import build_and_upload_bm25_index, ingest_uploaded_pdf
from analyst.providers.fireworks import FireworksClient
from analyst.retrieve import (
    QueryPlan,
    RetrievalMode,
    hybrid_retrieve,
    plan_query,
    rerank_chunks,
    resolve_candidate_documents,
)
from analyst.store.bm25_index import BM25Index
from analyst.store.db import (
    check_connection,
    clear_queries,
    delete_document_by_id,
    delete_query_by_id,
    fetch_companies_and_documents,
    get_chunk_by_id,
    get_connection,
    get_document_by_id,
    get_eval_run_by_id,
    get_query_by_id,
    insert_query_log_and_citations,
    list_documents,
    list_eval_runs,
    list_queries,
)
from analyst.store.storage import StorageClient
from cloud.parser.parsedoc import DocumentParser

logger = logging.getLogger(__name__)


@dataclass
class AppServices:
    """Container for initialized runtime services attached to `app.state`."""

    settings: Settings
    fireworks: FireworksClient
    storage: StorageClient
    bm25_index: BM25Index | None = None
    financebench_questions: dict[str, FinanceBenchQuestion] = field(default_factory=dict)
    parser: DocumentParser | None = None
    bm25_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


def _chunk_answer_tokens(text: str, chunk_size: int = 24) -> list[str]:
    if not text:
        return []
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _load_bm25_safely(settings: Settings, storage: StorageClient) -> BM25Index | None:
    local_dir = settings.bm25_local_dir
    try:
        if (local_dir / "chunk_meta.json").is_file():
            return BM25Index.load_local(local_dir)
        return BM25Index.download_from_storage(storage, local_dir)
    except (OSError, zipfile.BadZipFile, ValueError, RuntimeError) as exc:
        logger.warning("BM25 index unavailable at startup; falling back to dense search: %s", exc)
        return None


def _load_financebench_lookup(settings: Settings) -> dict[str, FinanceBenchQuestion]:
    try:
        questions = load_questions(settings.financebench_dir)
        return {q.financebench_id: q for q in questions}
    except FileNotFoundError:
        return {}


def _apply_explicit_filters(
    filters: AskFilters | None,
    companies: Sequence[dict[str, Any]],
    documents: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    if filters is None:
        return list(documents)

    company_name_by_slug = {
        str(c["slug"]): str(c.get("name") or c["slug"]).lower() for c in companies
    }
    doc_id_set = {str(did) for did in filters.document_ids} if filters.document_ids else None
    company_q = (filters.company_slug or filters.company or "").strip().lower()

    filtered: list[dict[str, Any]] = []
    for doc in documents:
        if doc_id_set is not None and str(doc["id"]) not in doc_id_set:
            continue
        if company_q:
            slug = str(doc["company_slug"]).lower()
            comp_name = company_name_by_slug.get(slug, slug)
            if company_q != slug and company_q != comp_name:
                continue
        if filters.fiscal_year is not None and doc.get("fiscal_year") != filters.fiscal_year:
            continue
        if filters.doc_type and str(doc.get("doc_type") or "").upper() != filters.doc_type.upper():
            continue
        filtered.append(doc)
    return filtered


def _run_db_read(settings: Settings, fn: Any, *args: Any, **kwargs: Any) -> Any:
    with get_connection(settings) as conn:
        return fn(conn, *args, **kwargs)


def create_app(
    settings: Settings | None = None,
    *,
    services_override: AppServices | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = services_override.settings if services_override is not None else (settings or get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        if services_override is not None:
            app.state.services = services_override
        else:
            storage = StorageClient(cfg)
            fireworks = FireworksClient(cfg)
            parser = DocumentParser(api_key=cfg.llama_cloud_api) if cfg.llama_cloud_api else None
            bm25_index = await asyncio.to_thread(_load_bm25_safely, cfg, storage)
            fb_lookup = await asyncio.to_thread(_load_financebench_lookup, cfg)
            app.state.services = AppServices(
                settings=cfg,
                fireworks=fireworks,
                storage=storage,
                bm25_index=bm25_index,
                financebench_questions=fb_lookup,
                parser=parser,
            )
        yield

    app = FastAPI(
        title="Earnings-Report Analyst API",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list or ["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_services() -> AppServices:
        services: AppServices | None = getattr(app.state, "services", None)
        if services is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Application services are not initialized.",
            )
        return services

    ServicesDep = Annotated[AppServices, Depends(get_services)]

    def verify_api_token(
        services: ServicesDep,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> None:
        expected = services.settings.api_auth_token
        if not expected:
            return

        candidate = ""
        if authorization and authorization.lower().startswith("bearer "):
            candidate = authorization[7:].strip()
        elif x_api_key:
            candidate = x_api_key.strip()

        if not candidate or not hmac.compare_digest(candidate, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API authentication token.",
            )

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz(services: ServicesDep) -> HealthResponse:
        db_info = await asyncio.to_thread(check_connection, services.settings)
        bm25 = services.bm25_index
        return HealthResponse(
            status="ok",
            database=str(db_info["database"]),
            document_count=int(db_info["document_count"]),
            bm25_loaded=bm25 is not None,
            bm25_chunk_count=len(bm25.chunk_meta) if bm25 is not None else 0,
        )

    @app.get(
        "/v1/documents",
        response_model=list[DocumentItem],
        dependencies=[Depends(verify_api_token)],
    )
    async def get_documents(
        services: ServicesDep,
        company: str | None = Query(default=None),
        fiscal_year: int | None = Query(default=None),
        doc_type: str | None = Query(default=None),
    ) -> list[DocumentItem]:
        rows = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            list_documents,
            company=company,
            fiscal_year=fiscal_year,
            doc_type=doc_type,
        )
        return [DocumentItem.model_validate(row) for row in rows]

    async def _refresh_bm25(services: AppServices) -> int:
        async with services.bm25_lock:
            def _rebuild() -> tuple[BM25Index | None, dict[str, Any]]:
                with get_connection(services.settings) as conn:
                    return build_and_upload_bm25_index(
                        conn,
                        services.storage,
                        local_dir=services.settings.bm25_local_dir,
                    )

            new_index, info = await asyncio.to_thread(_rebuild)
            services.bm25_index = new_index
            return int(info.get("chunk_count", 0))

    @app.post(
        "/v1/documents/upload",
        response_model=UploadDocumentResponse,
        dependencies=[Depends(verify_api_token)],
    )
    async def upload_document(
        services: ServicesDep,
        file: Annotated[UploadFile, File()],
        company_name: Annotated[str | None, Form()] = None,
        doc_type: Annotated[str | None, Form()] = None,
        fiscal_year: Annotated[int | None, Form()] = None,
        fiscal_quarter: Annotated[int | None, Form()] = None,
        tier: Annotated[str, Form()] = "cost_effective",
    ) -> UploadDocumentResponse:
        filename = (file.filename or "upload.pdf").strip()
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files (.pdf) are supported.",
            )
        if tier not in {"fast", "cost_effective", "agentic", "agentic_plus"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported parsing tier: {tier}",
            )

        payload = await file.read()
        max_bytes = services.settings.max_upload_mb * 1024 * 1024
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds maximum upload size of {services.settings.max_upload_mb} MB.",
            )
        if not payload.lstrip().startswith(b"%PDF-"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a valid PDF document.",
            )

        parser = services.parser
        if parser is None:
            if not services.settings.llama_cloud_api:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="LlamaCloud API key is not configured for PDF parsing.",
                )
            parser = DocumentParser(api_key=services.settings.llama_cloud_api)
            services.parser = parser

        def _ingest_temp() -> dict[str, Any]:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir) / Path(filename).name
                tmp_path.write_bytes(payload)
                return ingest_uploaded_pdf(
                    tmp_path,
                    filename,
                    settings=services.settings,
                    storage=services.storage,
                    fireworks=services.fireworks,
                    parser=parser,
                    company_name=company_name,
                    doc_type=doc_type,
                    fiscal_year=fiscal_year,
                    fiscal_quarter=fiscal_quarter,
                    tier=tier,
                )

        try:
            result = await asyncio.to_thread(_ingest_temp)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        if result["status"] == "ingested":
            bm25_count = await _refresh_bm25(services)
        else:
            bm25_count = (
                len(services.bm25_index.chunk_meta) if services.bm25_index is not None else 0
            )

        return UploadDocumentResponse(
            status=result["status"],
            document=DocumentItem.model_validate(result["document"]),
            chunk_count=int(result["chunk_count"]),
            bm25_chunk_count=bm25_count,
        )

    @app.delete(
        "/v1/documents/{document_id}",
        response_model=DeleteDocumentResponse,
        dependencies=[Depends(verify_api_token)],
    )
    async def delete_document(
        document_id: str,
        services: ServicesDep,
    ) -> DeleteDocumentResponse:
        deleted = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            delete_document_by_id,
            document_id,
        )
        if deleted is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

        storage_paths = [
            str(p)
            for p in (deleted.get("pdf_path"), deleted.get("parse_raw_path"))
            if p
        ]
        if storage_paths:
            try:
                await asyncio.to_thread(services.storage.remove_paths, storage_paths)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Failed to delete storage objects %s: %s", storage_paths, exc)

        bm25_count = await _refresh_bm25(services)
        remaining_docs = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            list_documents,
        )
        return DeleteDocumentResponse(
            deleted_id=str(deleted["id"]),
            doc_name=str(deleted["doc_name"]),
            remaining_documents=len(remaining_docs),
            bm25_chunk_count=bm25_count,
        )

    @app.get(
        "/v1/documents/{document_id}/pdf",
        response_model=SignedPdfResponse,
        dependencies=[Depends(verify_api_token)],
    )
    async def get_document_pdf(
        document_id: str,
        services: ServicesDep,
    ) -> SignedPdfResponse:
        doc = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            get_document_by_id,
            document_id,
        )
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

        expires_in = services.settings.signed_url_expires_in
        signed_url = await asyncio.to_thread(
            services.storage.create_signed_url,
            str(doc["pdf_path"]),
            expires_in=expires_in,
        )
        return SignedPdfResponse(
            document_id=str(doc["id"]),
            doc_name=str(doc["doc_name"]),
            url=signed_url,
            expires_in=expires_in,
        )

    @app.get(
        "/v1/chunks/{chunk_id}",
        response_model=ChunkResponse,
        dependencies=[Depends(verify_api_token)],
    )
    async def get_chunk(
        chunk_id: str,
        services: ServicesDep,
    ) -> ChunkResponse:
        chunk = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            get_chunk_by_id,
            chunk_id,
        )
        if chunk is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found.")
        return ChunkResponse.model_validate(chunk)

    @app.get(
        "/v1/queries",
        response_model=list[QueryHistoryItem],
        dependencies=[Depends(verify_api_token)],
    )
    async def get_queries(
        services: ServicesDep,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        search: str | None = Query(default=None),
    ) -> list[QueryHistoryItem]:
        rows = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            list_queries,
            limit=limit,
            offset=offset,
            search=search,
        )
        return [QueryHistoryItem.model_validate(row) for row in rows]

    @app.get(
        "/v1/queries/{query_id}",
        response_model=QueryResponse,
        dependencies=[Depends(verify_api_token)],
    )
    async def get_query(
        query_id: str,
        services: ServicesDep,
    ) -> QueryResponse:
        saved = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            get_query_by_id,
            query_id,
        )
        if saved is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query not found.")
        return QueryResponse.model_validate(saved)

    @app.delete(
        "/v1/queries/{query_id}",
        response_model=DeleteQueryResponse,
        dependencies=[Depends(verify_api_token)],
    )
    async def delete_query(
        query_id: str,
        services: ServicesDep,
    ) -> DeleteQueryResponse:
        deleted = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            delete_query_by_id,
            query_id,
        )
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query not found.")
        return DeleteQueryResponse(deleted_id=query_id)

    @app.delete(
        "/v1/queries",
        response_model=ClearHistoryResponse,
        dependencies=[Depends(verify_api_token)],
    )
    async def delete_all_queries(services: ServicesDep) -> ClearHistoryResponse:
        deleted_count = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            clear_queries,
        )
        return ClearHistoryResponse(deleted_count=int(deleted_count))

    @app.get(
        "/v1/eval/runs",
        response_model=list[EvalRunSummary],
        dependencies=[Depends(verify_api_token)],
    )
    async def get_eval_runs(
        services: ServicesDep,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[EvalRunSummary]:
        rows = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            list_eval_runs,
            limit=limit,
        )
        return [EvalRunSummary.model_validate(row) for row in rows]

    @app.get(
        "/v1/eval/runs/{run_id}",
        response_model=EvalRunDetail,
        dependencies=[Depends(verify_api_token)],
    )
    async def get_eval_run(
        run_id: str,
        services: ServicesDep,
    ) -> EvalRunDetail:
        run = await asyncio.to_thread(
            _run_db_read,
            services.settings,
            get_eval_run_by_id,
            run_id,
        )
        if run is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Eval run not found.")

        enriched_results: list[EvalResultItem] = []
        fb_lookup = services.financebench_questions
        for row in run.get("results", []):
            item = dict(row)
            q_meta = fb_lookup.get(str(item["financebench_id"]))
            if q_meta is not None:
                item["doc_name"] = q_meta.doc_name
                item["question_type"] = q_meta.question_type
                item["question"] = q_meta.question
                item["gold_answer"] = q_meta.answer
                item["gold_pages"] = [
                    {"doc_name": ev.doc_name, "page_number": ev.page_number_1based}
                    for ev in q_meta.evidence
                ]
            enriched_results.append(EvalResultItem.model_validate(item))

        return EvalRunDetail(
            id=str(run["id"]),
            config_name=str(run["config_name"]),
            config=dict(run.get("config") or {}),
            git_sha=run.get("git_sha"),
            summary_metrics=dict(run.get("summary_metrics") or {}),
            created_at=run.get("created_at"),
            results=enriched_results,
        )

    @app.post(
        "/v1/ask",
        dependencies=[Depends(verify_api_token)],
    )
    async def ask(
        request: AskRequest,
        services: ServicesDep,
    ) -> StreamingResponse:
        async def event_stream() -> AsyncGenerator[str]:
            started = time.perf_counter()
            question = request.question.strip()
            try:
                companies, documents = await asyncio.to_thread(
                    _run_db_read,
                    services.settings,
                    fetch_companies_and_documents,
                )
                if not documents:
                    empty_plan = {
                        "plan": QueryPlan(sub_queries=[question]).model_dump(),
                        "matched_company_slugs": [],
                        "candidate_document_ids": [],
                        "candidate_doc_names": [],
                        "used_fallback": True,
                        "resolution_stage": "empty_corpus",
                    }
                    empty_msg = (
                        "No documents are indexed yet. Upload a PDF document first to start "
                        "asking questions."
                    )
                    yield _format_sse("plan", empty_plan)
                    yield _format_sse("citations", {"citations": [], "calculations": []})
                    yield _format_sse("token", {"text": empty_msg})
                    yield _format_sse(
                        "done",
                        {
                            "query_id": "",
                            "answer": empty_msg,
                            "citations": [],
                            "calculations": [],
                            "grounding": {
                                "numbers": 0,
                                "grounded": 0,
                                "valid": True,
                                "grounding_rate": 1.0,
                                "issues": [],
                            },
                            "insufficient_evidence": True,
                            "retried": False,
                            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                            "cost_usd": 0.0,
                        },
                    )
                    return

                filtered_docs = _apply_explicit_filters(request.filters, companies, documents)
                has_explicit_filters = request.filters is not None

                plan, planner_usage = await asyncio.to_thread(
                    plan_query,
                    question,
                    services.fireworks,
                )
                resolved_plan = resolve_candidate_documents(plan, companies, filtered_docs)

                if has_explicit_filters and not filtered_docs:
                    allowed_doc_ids: list[str] | None = []
                elif has_explicit_filters and resolved_plan.used_fallback:
                    allowed_doc_ids = [str(d["id"]) for d in filtered_docs]
                elif resolved_plan.used_fallback:
                    allowed_doc_ids = None
                else:
                    allowed_doc_ids = resolved_plan.candidate_document_ids

                yield _format_sse("plan", resolved_plan.model_dump())

                retrieval_mode: RetrievalMode = (
                    "hybrid" if services.bm25_index is not None else "dense"
                )

                def _retrieve() -> list[Any]:
                    with get_connection(services.settings) as conn:
                        return hybrid_retrieve(
                            plan.sub_queries,
                            conn=conn,
                            bm25_index=services.bm25_index,  # type: ignore[arg-type]
                            fireworks=services.fireworks,
                            allowed_document_ids=allowed_doc_ids,
                            mode=retrieval_mode,
                            top_k_per_retriever=50,
                            top_k_fused=50,
                            rrf_k=60,
                        )

                candidates = await asyncio.to_thread(_retrieve)
                reranked = (
                    await asyncio.to_thread(
                        rerank_chunks,
                        question,
                        candidates,
                        services.fireworks,
                        top_n=8,
                    )
                    if candidates
                    else []
                )

                generated = await asyncio.to_thread(
                    generate_answer,
                    question,
                    reranked,
                    services.fireworks,
                    use_calculator=True,
                    use_validator=True,
                )

                citations_payload = [c.model_dump() for c in generated.citations]
                calcs_payload = [c.model_dump() for c in generated.calculations]
                yield _format_sse(
                    "citations",
                    {"citations": citations_payload, "calculations": calcs_payload},
                )

                for piece in _chunk_answer_tokens(generated.answer):
                    yield _format_sse("token", {"text": piece})

                planner_cost = estimate_cost_usd(
                    int(planner_usage.get("prompt_tokens", 0)),
                    int(planner_usage.get("completion_tokens", 0)),
                )
                total_cost_usd = round(planner_cost + generated.cost_usd, 6)
                total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                grounding_payload = {
                    "numbers": generated.grounding.numbers_total,
                    "grounded": generated.grounding.numbers_grounded,
                    "valid": generated.grounding.valid,
                    "grounding_rate": generated.grounding.grounding_rate,
                    "issues": generated.grounding.issues,
                }

                def _persist_query() -> str:
                    with get_connection(services.settings) as conn:
                        qid = insert_query_log_and_citations(
                            conn,
                            question=question,
                            plan=resolved_plan.model_dump(),
                            answer=generated.answer,
                            grounding=grounding_payload,
                            latency_ms=total_latency_ms,
                            cost_usd=total_cost_usd,
                            citations=citations_payload,
                            calculations=calcs_payload,
                            insufficient_evidence=generated.insufficient_evidence,
                        )
                    return str(qid)

                query_id = await asyncio.to_thread(_persist_query)

                yield _format_sse(
                    "done",
                    {
                        "query_id": query_id,
                        "answer": generated.answer,
                        "citations": citations_payload,
                        "calculations": calcs_payload,
                        "grounding": grounding_payload,
                        "insufficient_evidence": generated.insufficient_evidence,
                        "retried": generated.retried,
                        "latency_ms": total_latency_ms,
                        "cost_usd": total_cost_usd,
                    },
                )
            except Exception as exc:
                logger.exception("Error while streaming /v1/ask")
                yield _format_sse("error", {"detail": str(exc)})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
