# Ocaria Analyst

> Financial-filings Q&A with verifiable `[cN]` page- and bounding-box-level PDF citations, evaluated on [FinanceBench](https://github.com/patronus-ai/financebench). *(Package: `llamaindex-ocaria`)*

Ask natural-language questions across SEC filings (`10-K`, `10-Q`, `8-K`) and earnings releases. Every factual claim is grounded against retrieved source chunks, numerical calculations are evaluated in Python, and clicking any `[cN]` citation opens the original PDF page with the exact source region highlighted.

- [Technical Architecture](ARCHITECTURE.md)
- [FinanceBench Pilot Evaluation Report](output/eval/EVALUATION_REPORT.md)

---

## Key Features

- **Structure-aware PDF ingestion** ([`cloud/parser/parsedoc.py`](cloud/parser/parsedoc.py), [`analyst/ingest/pipeline.py`](analyst/ingest/pipeline.py), [`analyst/ingest/chunker.py`](analyst/ingest/chunker.py))
  - SHA-256 deduplication so no document is ever parsed twice.
  - Zero-API-cost local page-count & LlamaCloud credit estimator ([`analyst/ingest/estimate.py`](analyst/ingest/estimate.py)).
  - Heading-stack `section_path` tracking, intact or header-repeating row-split markdown tables, contextual headers, and `[0, 1]`-normalized bounding boxes.
  - Raw LlamaCloud parse JSON archived gzipped in Supabase Storage for `--rechunk` rebuilds without re-parsing.
- **Query-planned hybrid retrieval** ([`analyst/retrieve/`](analyst/retrieve/))
  - Fireworks LLM JSON-schema query planner that decomposes sub-queries and resolves companies, fiscal years, and document types against the corpus (with whole-corpus fallback when omitted).
  - Document-masked `bm25s` sparse search + Supabase `pgvector` HNSW cosine search fused with Reciprocal Rank Fusion (`k=60`).
  - Fireworks `qwen3-reranker-8b` reranks fused candidates down to the top 8 chunks.
- **Grounded generation & verification** ([`analyst/generate/`](analyst/generate/))
  - Numbered `[c1]`…`[c8]` context generation with structured JSON output.
  - Safe Python AST calculator ([`analyst/generate/calculator.py`](analyst/generate/calculator.py)) for ratios, margins, and growth rates.
  - Citation + numeric grounding validator ([`analyst/generate/validator.py`](analyst/generate/validator.py)) with automatic single-retry feedback.
- **Next.js 16 Web UI** ([`web/`](web/))
  - `/ask`: Streaming SSE chat workspace with an interactive `react-pdf` viewer and normalized bounding-box highlight overlays.
  - `/documents`: Filing library with live PDF upload (`POST /v1/documents/upload`, automatic `bm25s` index refresh) and document deletion.
  - `/history`: Searchable persisted query history.
  - `/eval`: Evaluation dashboard displaying runs, ablation metrics, and per-question drill-down.
  - Server-side `/api/*` proxy route handlers ([`web/src/lib/backend.ts`](web/src/lib/backend.ts), [`web/src/lib/rate-limit.ts`](web/src/lib/rate-limit.ts)) inject `BACKEND_API_TOKEN` and enforce per-IP sliding-window rate limiting so backend tokens and provider keys never reach the browser.
- **FinanceBench evaluation harness** ([`eval/`](eval/))
  - Evaluates `shared` corpus, `single` gold document, and `oracle` full-page settings across retrieval (`M2`) and end-to-end (`M3`) stages.
  - Cross-family offline LLM judge ([`eval/judge.py`](eval/judge.py)) for answer correctness and citation precision, with Postgres persistence (`eval_run` and `eval_result`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        FB["FinanceBench Dataset"]
        UP["Web PDF Upload"]
    end

    subgraph Ingestion["Ingestion Pipeline (Python)"]
        DEDUP["SHA-256 Dedup"]
        PARSE["LlamaCloud DocumentParser"]
        CHUNK["Structure-Aware Chunker"]
        EMB["Fireworks Embeddings (1024-d)"]
    end

    subgraph Supabase
        PG[("Postgres + pgvector")]
        ST[("Storage: PDFs, raw .json.gz, bm25s index")]
    end

    subgraph Query["FastAPI Backend (/v1/ask SSE)"]
        QP["Query Planner + Doc Resolver"]
        HYB["Hybrid Retrieval (bm25s + pgvector, RRF k=60)"]
        RR["Fireworks Rerank (top-8)"]
        GEN["Cited Generator + AST Calculator + Validator"]
    end

    subgraph Web["Next.js 16 App"]
        UI["/ask, /documents, /history, /eval"]
        PROXY["/api/* Proxy + Rate Limiter"]
    end

    EVAL["Offline Eval (eval/run_eval.py + Cross-Family Judge)"]

    FB --> DEDUP
    UP --> DEDUP
    DEDUP --> PARSE --> CHUNK --> EMB --> PG
    DEDUP --> ST
    PARSE --> ST
    CHUNK --> ST

    UI --> PROXY --> QP --> HYB --> RR --> GEN --> PROXY
    HYB --> PG
    HYB --> ST
    EVAL --> QP
    EVAL --> PG
```

---

## Tech Stack

| Layer | Technology | Notes |
|---|---|---|
| Document parsing | LlamaCloud (`llama-cloud`, [`cloud/parser/parsedoc.py`](cloud/parser/parsedoc.py)) | Default `cost_effective` tier (`expand=["markdown", "items"]`) |
| Embeddings | Fireworks `accounts/fireworks/models/qwen3-embedding-8b` | `EMBED_DIMENSIONS=1024` (pgvector HNSW `vector` cap is 2,000) |
| Reranker | Fireworks `accounts/fireworks/models/qwen3-reranker-8b` | Reranks top-50 fused candidates to top-8 |
| LLM & offline judge | Fireworks AI serverless chat models | `FIREWORKS_LLM_MODEL` for API; separate family `FIREWORKS_JUDGE_MODEL` in `eval/judge.py` only |
| Retrieval & storage | `bm25s`, Supabase Postgres (`pgvector` HNSW + `pg_trgm`), Supabase Storage | `filings` bucket stores PDFs, gzipped parse JSON, and `bm25s` index |
| Backend API | Python 3.14 (`uv`), FastAPI, Uvicorn, SSE, `psycopg`, Pydantic v2 | Async FastAPI with SSE streaming and Postgres connection management |
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, `react-pdf`, Lucide | Interactive PDF page rendering with `[0, 1]` bbox overlays |

---

## FinanceBench Pilot Evaluation Results

Evaluated on the **5-document pilot corpus** (255 pages, 1,171 chunks, 10 FinanceBench open-source questions; the full FinanceBench corpus spans 84 PDFs, 12,013 pages, and 150 questions).

In the realistic **`shared`** corpus setting, the full pipeline (`m3_full`) reached **100.0% evidence-page Recall@5**, **80.0% answer accuracy**, **0.0% refusals**, **100.0% citation precision**, and **100.0% numeric grounding** at **\$0.00577 per query** (compared with a **90.0%** Oracle upper bound).

### M2 Retrieval Ablations

| Setting | Config | Questions | Narrow Doc Res. | Recall@1 | Recall@3 | Recall@5 | Recall@8 | MRR | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared` | `bm25_only` | 10 | 0.0% | 30.0% | 50.0% | 50.0% | 60.0% | 0.379 | 71 | 262 |
| `shared` | `dense_only` | 10 | 0.0% | 35.0% | 60.0% | 65.0% | 75.0% | 0.539 | 795 | 1,465 |
| `shared` | `hybrid_rrf` | 10 | 0.0% | 50.0% | 75.0% | 75.0% | 75.0% | 0.617 | 668 | 1,029 |
| `shared` | `hybrid_planner` | 10 | 70.0% | 60.0% | 80.0% | 90.0% | 90.0% | 0.825 | 5,114 | 8,796 |
| `shared` | `hybrid_planner_rerank` | 10 | 70.0% | 55.0% | 95.0% | **100.0%** | **100.0%** | 0.800 | 7,288 | 10,417 |
| `single` | `hybrid_planner_rerank` | 10 | 100.0% | 60.0% | 100.0% | **100.0%** | **100.0%** | **0.850** | 7,014 | 9,341 |

### M3 End-to-End Generation & Judge Ablations

| Setting | Config | Doc Res. | Recall@5 | Correct | Refused | Cit. Prec. | Grounded | Avg Cost | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared` | `m3_no_calc_val` | 70.0% | 100.0% | 80.0% | 0.0% | 95.0% | 83.7% | \$0.00616 | 20,582 | 53,012 |
| `shared` | `m3_full` | 70.0% | 100.0% | 80.0% | 0.0% | **100.0%** | **100.0%** | \$0.00577 | 19,536 | 50,691 |
| `oracle` | `m3_full` | 100.0% | 100.0% | **90.0%** | 0.0% | **100.0%** | **100.0%** | \$0.00271 | 11,509 | 18,577 |

See [`output/eval/EVALUATION_REPORT.md`](output/eval/EVALUATION_REPORT.md) for the per-question drill-down and error analysis.

---

## Project Structure

```text
llamaindex-ocaria/
├── analyst/
│   ├── config.py                   # Typed pydantic-settings configuration
│   ├── providers/
│   │   └── fireworks.py            # Fireworks chat, embeddings, and rerank client
│   ├── ingest/
│   │   ├── financebench.py         # FinanceBench downloader & document registry
│   │   ├── estimate.py             # Local page-count & LlamaCloud cost estimator
│   │   ├── chunker.py              # Structure-aware chunker & normalized bboxes
│   │   └── pipeline.py             # Dedup -> parse -> store -> chunk -> embed -> bm25s
│   ├── store/
│   │   ├── db.py                   # Postgres + pgvector queries & persistence
│   │   ├── storage.py              # Supabase Storage PDF & raw parse archive client
│   │   └── bm25_index.py           # Global bm25s index builder/loader with doc masking
│   ├── retrieve/
│   │   ├── planner.py              # LLM query planner & company/year/type resolver
│   │   ├── hybrid.py               # Document-masked bm25s + pgvector RRF fusion
│   │   └── rerank.py               # Fireworks reranking
│   ├── generate/
│   │   ├── answer.py               # Cited JSON-schema generation & retry loop
│   │   ├── calculator.py           # Safe Python AST arithmetic evaluator
│   │   └── validator.py            # Citation & numeric grounding validator
│   └── api/
│       ├── main.py                 # FastAPI app, SSE /v1/ask, filings/history/eval routes
│       └── schemas.py              # Pydantic API request/response models
├── cloud/parser/parsedoc.py        # LlamaCloud DocumentParser wrapper
├── eval/
│   ├── run_eval.py                 # M2 retrieval & M3 end-to-end FinanceBench runner
│   ├── judge.py                    # Cross-family offline LLM judge
│   ├── metrics.py                  # Recall@k, MRR, doc resolution, accuracy aggregation
│   └── export_pdf.py               # Headless Chrome/Edge PDF carousel report exporter
├── supabase/migrations/            # Postgres schema, pgvector HNSW, RLS, query history
├── web/
│   └── src/
│       ├── app/                    # Next.js pages (/ask, /documents, /history, /eval) & /api/* proxies
│       ├── components/             # Workspace, react-pdf viewer, upload panel, eval dashboard
│       └── lib/                    # Backend proxy helper, rate limiter, SSE parser, types
├── tests/                          # Pytest suites (M0-M4, history, upload)
├── main.py                         # Standalone LlamaCloud parser example (docs/uber-earnings.pdf)
└── ARCHITECTURE.md                 # System design & milestone specifications
```

---

## Getting Started

### Prerequisites

- **Python 3.14+** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** and `npm`
- A **Supabase** project (Postgres with `pgvector` + Storage)
- **LlamaCloud** API key and **Fireworks AI** API key

### 1. Install Dependencies

```bash
# Backend & CLI dependencies
uv sync

# Frontend dependencies (postinstall automatically copies the react-pdf worker to web/public/)
cd web
npm install
```

### 2. Configure Environment Variables

Create a root `.env` file for the Python backend and CLI tools (see [`analyst/config.py`](analyst/config.py)):

```env
# Required
LLAMA_CLOUD_API=...
FIREWORKS_API_KEY=...
FIREWORKS_LLM_MODEL=accounts/fireworks/models/<generator-model>
FIREWORKS_JUDGE_MODEL=accounts/fireworks/models/<cross-family-judge-model>
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=...
SUPABASE_DB_URL=postgresql://postgres:<password>@db.<project-ref>.supabase.co:5432/postgres

# Optional (shown with defaults)
FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1
FIREWORKS_EMBED_MODEL=accounts/fireworks/models/qwen3-embedding-8b
FIREWORKS_RERANK_MODEL=accounts/fireworks/models/qwen3-reranker-8b
EMBED_DIMENSIONS=1024
SUPABASE_STORAGE_BUCKET=filings
API_AUTH_TOKEN=
CORS_ORIGINS=http://localhost:3000
MAX_UPLOAD_MB=50
MAX_UPLOAD_PAGES=400
```

Configure the Next.js proxy in `web/.env.local` (copied from [`web/.env.example`](web/.env.example)):

```env
BACKEND_API_URL=http://127.0.0.1:8000
BACKEND_API_TOKEN=
```

If you set `API_AUTH_TOKEN` in the root `.env`, set `BACKEND_API_TOKEN` to the exact same value so the Next.js `/api/*` handlers can authenticate with FastAPI.

### 3. Database & Storage Setup

1. Apply the SQL migrations in order against your Supabase Postgres database (via the Supabase SQL Editor or Supabase CLI):
   - [`supabase/migrations/20261209000001_initial_schema.sql`](supabase/migrations/20261209000001_initial_schema.sql)
   - [`supabase/migrations/20261209000002_query_history_fields.sql`](supabase/migrations/20261209000002_query_history_fields.sql)
2. Create a private Supabase Storage bucket named `filings` (or match `SUPABASE_STORAGE_BUCKET`).

### 4. Ingest Documents (FinanceBench CLI)

```bash
# 1. Download FinanceBench questions & filing PDFs into data/financebench/
uv run python -m analyst.ingest.financebench --download

# 2. Run zero-API-cost local page-count & LlamaCloud credit estimate
uv run python -m analyst.ingest.estimate

# 3. Preview target documents without making external API calls
uv run python -m analyst.ingest.pipeline --pilot --dry-run

# 4. Ingest the 5-document pilot corpus and build the bm25s index
uv run python -m analyst.ingest.pipeline --pilot
```

Other useful ingestion flags:
- `--docs <DOC_NAME ...>`: ingest specific filings by `doc_name`
- `--all`: ingest all 84 FinanceBench filings
- `--tier fast|cost_effective|agentic|agentic_plus`: select LlamaCloud parsing tier (default: `cost_effective`)
- `--rechunk`: rebuild chunks, embeddings, and `bm25s` from stored `.json.gz` parse files without re-calling LlamaCloud

### 5. Run the App Locally

Start the FastAPI backend:

```bash
uv run uvicorn analyst.api.main:app --reload --port 8000
```

In a separate terminal, start the Next.js frontend:

```bash
cd web
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) to access `/ask`, `/history`, `/documents`, and `/eval`.

---

## Running Evaluations

```bash
# M2 retrieval ablation suite (bm25_only, dense_only, hybrid_rrf, hybrid_planner, hybrid_planner_rerank)
uv run python -m eval.run_eval --stage retrieval --setting shared --config all --pilot --save-db

# M3 end-to-end generation + offline judge ablations (m3_no_calc_val, m3_full)
uv run python -m eval.run_eval --stage full --setting shared --config all --pilot --save-db

# Oracle upper bound (gold full-page evidence passed directly to generator)
uv run python -m eval.run_eval --stage full --setting oracle --config m3_full --pilot --save-db
```

Evaluation runs write JSON and Markdown summaries to `output/eval/` and, with `--save-db`, persist results to Postgres for the `/eval` UI dashboard. You can also export a 6-page PDF report from saved M2/M3 JSON outputs using local Chrome/Edge:

```bash
uv run python -m eval.export_pdf
```

---

## API Reference

When `API_AUTH_TOKEN` is set, include `Authorization: Bearer <API_AUTH_TOKEN>` or `X-API-Key: <API_AUTH_TOKEN>` on all `/v1/*` requests.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/healthz` | Database connectivity, document count, and `bm25s` index status |
| `POST` | `/v1/ask` | Stream SSE events (`plan`, `citations`, `token`, `done`, `error`) for a question |
| `GET` | `/v1/documents` | List ingested filings (`company`, `fiscal_year`, `doc_type` filters) |
| `POST` | `/v1/documents/upload` | Upload, parse, chunk, embed, and index a PDF (refreshes `bm25s`) |
| `DELETE` | `/v1/documents/{document_id}` | Delete a document, its Storage artifacts, and refresh `bm25s` |
| `GET` | `/v1/documents/{document_id}/pdf` | Generate a short-lived signed Supabase Storage URL for the PDF |
| `GET` | `/v1/chunks/{chunk_id}` | Retrieve chunk content, page number, and normalized bounding boxes |
| `GET` | `/v1/queries` | List saved query history (`limit`, `offset`, `search`) |
| `GET` | `/v1/queries/{query_id}` | Fetch a saved query and its citations/calculations |
| `DELETE` | `/v1/queries/{query_id}` | Delete a single saved query |
| `DELETE` | `/v1/queries` | Clear all saved query history |
| `GET` | `/v1/eval/runs` | List persisted FinanceBench evaluation runs |
| `GET` | `/v1/eval/runs/{run_id}` | Fetch run details, summary metrics, and per-question results |

---

## Development & Testing

```bash
# Backend tests and linter
uv run pytest
uv run ruff check .

# Frontend linter and production build
cd web
npm run lint
npm run build

# Standalone LlamaCloud DocumentParser example (parses docs/uber-earnings.pdf into output/)
uv run python main.py
```

---

## License

This project is licensed for **educational and non-commercial use only**. Commercial use is prohibited without prior written approval from the author (`Tuhin Karmakar`). See [`LICENSE.md`](LICENSE.md) for full terms.
