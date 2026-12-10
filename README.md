# Ocaria Analyst

> Financial-filings Q&A with verifiable `[cN]` page- and bounding-box-level PDF citations, evaluated on [FinanceBench](https://github.com/patronus-ai/financebench).

Ocaria Analyst answers natural-language questions across SEC filings (`10-K`, `10-Q`, `8-K`) and earnings releases. Every factual claim is grounded against retrieved source passages, financial calculations are evaluated in Python, and clicking any `[cN]` citation opens the original PDF page with the exact source region highlighted.

For system design, tech stack, database schema, and API details, see [`ARCHITECTURE.md`](ARCHITECTURE.md). For full benchmark ablations and error analysis, see [`output/eval/EVALUATION_REPORT.md`](output/eval/EVALUATION_REPORT.md).

---

## Features

- **Structure-aware PDF ingestion** — Parses filings with LlamaCloud (`DocumentParser`), deduplicates by SHA-256, preserves heading paths and intact/row-split tables, stores `[0, 1]` bounding boxes, and includes a zero-API-cost local page/credit estimator.
- **Query-planned hybrid retrieval** — Decomposes questions and resolves companies, fiscal years, and document types with an LLM planner, then runs document-masked `bm25s` + Supabase `pgvector` (RRF) and Fireworks `qwen3-reranker-8b`.
- **Cited & validated generation** — Produces inline `[cN]` citations, evaluates ratios and margins via a safe Python AST calculator, and verifies numeric grounding with automatic single-retry feedback.
- **Next.js 16 web app** — Includes streaming SSE chat with `react-pdf` bounding-box highlights (`/ask`), a document library with live PDF upload/deletion (`/documents`), searchable query history (`/history`), and an evaluation dashboard (`/eval`).
- **Secure server-side proxy** — Next.js `/api/*` route handlers inject `BACKEND_API_TOKEN` and enforce per-IP rate limiting so API keys never reach the browser.
- **FinanceBench evaluation harness** — Evaluates `shared`, `single`, and `oracle` settings across retrieval and end-to-end generation using a cross-family offline LLM judge.

---

## Evaluation Summary

Evaluated on the **5-document FinanceBench pilot corpus** (255 pages, 1,171 chunks, 10 questions). In the realistic **`shared`** corpus setting, `m3_full` achieved **100.0% Recall@5**, **80.0% answer accuracy**, **0.0% refusals**, **100.0% citation precision**, and **100.0% numeric grounding** at **\$0.00577/query** (vs. a **90.0%** Oracle upper bound).

- **Retrieval Recall@5 progression (`shared`):** `bm25_only` (50.0%) → `dense_only` (65.0%) → `hybrid_rrf` (75.0%) → `+planner` (90.0%) → `+rerank` (**100.0%**, MRR `0.800`).

| Setting | Config | Recall@5 | Correct | Refused | Cit. Prec. | Grounded | Avg Cost | p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `shared` | `m3_no_calc_val` | 100.0% | 80.0% | 0.0% | 95.0% | 83.7% | \$0.00616 | 20,582 |
| `shared` | `m3_full` | 100.0% | 80.0% | 0.0% | **100.0%** | **100.0%** | \$0.00577 | 19,536 |
| `oracle` | `m3_full` | 100.0% | **90.0%** | 0.0% | **100.0%** | **100.0%** | \$0.00271 | 11,509 |

See [`output/eval/EVALUATION_REPORT.md`](output/eval/EVALUATION_REPORT.md) for the full M2/M3 tables and per-question breakdown.

---

## How to Run

### Prerequisites

- **Python 3.14+** with [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** with `npm`
- **Supabase** project (Postgres with `pgvector` + Storage)
- **LlamaCloud** API key and **Fireworks AI** API key

### 1. Install dependencies

```bash
uv sync
cd web && npm install
```

### 2. Configure environment variables

Create a root `.env` file (see [`analyst/config.py`](analyst/config.py) for optional settings like `API_AUTH_TOKEN`, `EMBED_DIMENSIONS`, and upload limits):

```env
LLAMA_CLOUD_API=...
FIREWORKS_API_KEY=...
FIREWORKS_LLM_MODEL=accounts/fireworks/models/<generator-model>
FIREWORKS_JUDGE_MODEL=accounts/fireworks/models/<cross-family-judge-model>
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=...
SUPABASE_DB_URL=postgresql://postgres:<password>@db.<project-ref>.supabase.co:5432/postgres
```

Create `web/.env.local` from [`web/.env.example`](web/.env.example):

```env
BACKEND_API_URL=http://127.0.0.1:8000
BACKEND_API_TOKEN=
```

### 3. Set up Supabase

1. Apply the migrations in [`supabase/migrations/`](supabase/migrations/) in order:
   - `20261209000001_initial_schema.sql`
   - `20261209000002_query_history_fields.sql`
2. Create a private Supabase Storage bucket named `filings`.

### 4. Ingest documents (optional — or upload PDFs in `/documents`)

```bash
uv run python -m analyst.ingest.financebench --download   # Download FinanceBench dataset
uv run python -m analyst.ingest.estimate                 # Free local page/cost report
uv run python -m analyst.ingest.pipeline --pilot         # Ingest 5-doc pilot + build bm25s index
```

### 5. Start the backend and frontend

```bash
# Terminal 1: FastAPI backend
uv run uvicorn analyst.api.main:app --reload --port 8000

# Terminal 2: Next.js web app
cd web && npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

### Run evaluations and tests

```bash
uv run python -m eval.run_eval --stage retrieval --setting shared --config all --pilot --save-db
uv run python -m eval.run_eval --stage full --setting shared --config all --pilot --save-db
uv run pytest
```

---

## License

This project is licensed for **educational and non-commercial use only**. Commercial use is prohibited without prior written approval from the author (`Tuhin Karmakar`). See [`LICENSE.md`](LICENSE.md) for full terms.
