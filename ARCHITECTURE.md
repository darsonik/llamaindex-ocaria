# Earnings-Report Analyst with Cited Answers: Technical Architecture (v2)

**Pitch:** Ask natural-language questions about public-company filings. Every answer cites the page and highlights the source region. The system is **evaluated on FinanceBench**.

---

## 0. Decisions log

| Decision | Choice | Implication |
|---|---|---|
| LLM, embeddings, reranker | **Fireworks AI serverless** | One provider and one API key. Fireworks uses an OpenAI-compatible API, so the `openai` Python SDK works with a custom `base_url` |
| UI | **Next.js** | App Router, TypeScript, Tailwind + shadcn/ui, hosted on Vercel |
| Database | **Supabase** | Postgres + pgvector for chunks and vectors, Supabase Storage for PDFs and raw parse JSON |
| Target corpus and eval | **FinanceBench** | Corpus = the filings that FinanceBench questions reference (10-Ks, 10-Qs, 8-Ks, earnings reports). Earnings decks like Uber's become a stretch goal |

---

## 1. Goals and non-goals

| Goals | Non-goals (v1) |
|---|---|
| Accurate answers about financial filings, with page and region citations | Live market data, investment advice |
| Headline result on FinanceBench in the realistic **shared-corpus** setting | Thousands of concurrent users |
| Measured retrieval, answer correctness, citation quality, cost and latency | Fine-tuning |
| Never pay to parse the same document twice | Ingesting arbitrary EDGAR filings (stretch) |
| Deployed demo + public evaluation dashboard | |

> [!NOTE]
> The FinanceBench paper reported that GPT-4-Turbo with a shared vector store got 81% of questions wrong or refused them. That makes it a clear, well-known baseline to measure against.

---

## 2. System overview

```mermaid
flowchart LR
    subgraph Sources
        FB["FinanceBench repo (questions + PDFs)"]
        UP["PDF upload (stretch: IR decks, EDGAR)"]
    end

    subgraph Ingestion["Ingestion (Python CLI / job)"]
        REG["Doc registry + SHA-256 dedup"]
        EST["Page-count cost estimate"]
        PARSE["DocumentParser (LlamaCloud)"]
        CHUNK["Structure-aware chunker"]
        EMB["Fireworks embeddings"]
        IDX["Index writer"]
    end

    subgraph Supabase
        PG[("Postgres + pgvector")]
        ST[("Storage: PDFs, raw parse JSON, bm25s index")]
    end

    subgraph API["FastAPI (Python)"]
        QP["Query planner (Fireworks LLM, JSON schema)"]
        HYB["Hybrid retrieval (bm25s + pgvector, RRF)"]
        RR["Fireworks rerank"]
        GEN["Cited answer generation (Fireworks LLM)"]
        VAL["Citation + numeric grounding validator"]
    end

    WEB["Next.js on Vercel (chat, PDF viewer, eval dashboard)"]
    EVAL["Eval harness (FinanceBench)"]
    OBS["Langfuse tracing"]

    FB --> REG
    UP --> REG
    REG --> EST --> PARSE --> CHUNK --> EMB --> IDX
    REG --> ST
    PARSE --> ST
    IDX --> PG
    IDX --> ST

    WEB --> QP --> HYB --> RR --> GEN --> VAL --> WEB
    HYB --> PG
    HYB --> ST
    WEB --> ST
    EVAL --> QP
    EVAL --> PG
    API -.-> OBS
```

---

## 3. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Parsing | LlamaCloud via existing `DocumentParser` | `cost_effective` tier for long filings. Benchmark `agentic` on the subset with heavy tables |
| Embeddings | Fireworks `fireworks/qwen3-embedding-8b`, **`dimensions=1024`** | Supports shortening vectors with little quality loss. Queries get an instruction prefix; documents don't |
| Reranker | Fireworks `/v1/rerank` with `qwen3-reranker-8b` | Reranks ~50 candidates down to the top 8 |
| Generator LLM | Fireworks serverless chat model, set by env var | Needs JSON-schema output support. Pick by eval results, not by hype |
| Judge LLM | A **different model family** from the generator | **Offline evaluation only** (`eval/judge.py`): grades answer correctness and citation precision (§9.2). Never called by the API. A different family reduces a model favoring its own answers |
| Keyword search | `bm25s` (existing dependency) | Index saved to Supabase Storage and loaded when the API starts |
| Vector store | Supabase pgvector, HNSW index | Metadata filters in SQL |
| API | FastAPI + SSE | Python 3.14, managed with `uv` |
| UI | Next.js (App Router, TS), Tailwind, shadcn/ui, `react-pdf` | Renders the original PDF page with a bbox overlay |
| Observability | Langfuse | Traces, token cost, latency per step |
| CI | GitHub Actions | Lint, unit tests, eval smoke test (~20 questions) |

Environment variables (stored in `.env`, never committed):
```text
LLAMA_CLOUD_API=...
FIREWORKS_API_KEY=...
FIREWORKS_LLM_MODEL=accounts/fireworks/models/<generator>
FIREWORKS_JUDGE_MODEL=accounts/fireworks/models/<judge>   # eval harness only (eval/judge.py), never in the request path
FIREWORKS_EMBED_MODEL=fireworks/qwen3-embedding-8b
FIREWORKS_RERANK_MODEL=accounts/fireworks/models/qwen3-reranker-8b
SUPABASE_URL=...
SUPABASE_SERVICE_ROLE_KEY=...      # server-side only, never shipped to the browser
SUPABASE_DB_URL=postgresql://...   # direct connection for the ingestion pipeline
```

> [!WARNING]
> pgvector's HNSW index on the `vector` type supports **at most 2,000 dimensions**. Qwen3-Embedding-8B returns 4,096 by default. Always request `dimensions=1024`, or `halfvec` would be needed. Mixing dimensions breaks the index.

---

## 4. Ingestion pipeline (FinanceBench-first)

### 4.1 Corpus source
The `patronus-ai/financebench` GitHub repo contains:
- `data/financebench_open_source.jsonl`: 150 questions with `question`, `answer`, `justification`, `question_type`, `doc_name`, and `evidence[]` (`evidence_text`, `evidence_doc_name`, **zero-indexed** `evidence_page_num`, `evidence_text_full_page`)
- `pdfs/`: the source filings, named by `doc_name` (e.g. `ADOBE_2017_10K`)

The `doc_name` convention `{COMPANY}_{PERIOD}_{TYPE}` provides the company, period and document-type metadata for free. No EDGAR scraping is needed for v1.

### 4.2 Flow

```mermaid
sequenceDiagram
    participant CLI as ingest CLI
    participant DB as Supabase Postgres
    participant ST as Supabase Storage
    participant P as DocumentParser
    participant C as Chunker
    participant E as Fireworks embeddings

    CLI->>CLI: load questions, collect unique doc_names
    CLI->>CLI: estimate step: count PDF pages locally (no API cost)
    loop each document
        CLI->>DB: lookup by sha256
        alt already ingested
            DB-->>CLI: skip
        else new
            CLI->>ST: upload PDF
            CLI->>P: parse (tier by doc type, expand=[markdown, items])
            P-->>CLI: ParsingGetResponse
            CLI->>ST: save raw JSON (gzip)
            CLI->>DB: insert document + pages
            CLI->>C: chunks from items (+ bboxes, page_number)
            C->>E: embed in batches (dimensions=1024)
            E-->>DB: insert chunks + vectors
        end
    end
    CLI->>ST: rebuild + upload bm25s index
```

### 4.3 Cost control

> [!IMPORTANT]
> 10-K filings are often 100–300 pages. **Step 1 is a free estimate:** count pages across the documents the 150 questions use, then multiply by the LlamaCloud tier rate before parsing anything. Parse a 5-document pilot first, check chunk quality, then run the rest.

- `cost_effective` is the default for filings. Use `agentic` only if pilot results show table-extraction problems.
- No `images_to_save`: the UI renders the original PDF with `react-pdf`, so screenshots aren't needed. That saves parsing cost and storage.
- Raw parse JSON goes to **Storage**, not a Postgres `jsonb` column, to stay well within Supabase's database size limit.
- Every step can safely be re-run: dedup by SHA-256, and chunks are rebuilt from stored raw JSON without parsing again.

### 4.4 Structure-aware chunking
Built from the parsed `items`, which have `type` (`heading`, `text`, `table`, ...), `level`, `md` and `bbox`:
1. Walk the items in order and keep a stack of current headings, so each chunk knows its section path, e.g. `Item 8 > Consolidated Statements of Cash Flows`.
2. **Tables stay whole.** Large tables are split by rows, with the header row repeated in every piece.
3. Text is grouped under its heading up to ~500 tokens, with a small overlap.
4. **Context header** added before embedding:
   ```text
   [ADOBE | FY2017 | 10-K | p.54 | Item 8 > Consolidated Statements of Cash Flows]
   ```
5. Each chunk stores `page_number` (1-based) and its `bboxes`, scaled to 0–1 by `page_width` / `page_height` so the UI can draw them on any render size.

---

## 5. Data model (Supabase Postgres)

```mermaid
erDiagram
    COMPANY ||--o{ DOCUMENT : files
    DOCUMENT ||--o{ PAGE : contains
    PAGE ||--o{ CHUNK : yields
    QUERY_LOG ||--o{ CITATION : has
    CHUNK ||--o{ CITATION : cited_by
    EVAL_RUN ||--o{ EVAL_RESULT : contains

    COMPANY {
        text slug PK
        text name
        text ticker
    }
    DOCUMENT {
        uuid id PK
        text company_slug FK
        text doc_name UK
        text doc_type
        int fiscal_year
        int fiscal_quarter
        text source
        text sha256 UK
        int page_count
        text pdf_path
        text parse_raw_path
        text parse_tier
        timestamptz parsed_at
    }
    PAGE {
        uuid id PK
        uuid document_id FK
        int page_number
        text markdown
        float width
        float height
    }
    CHUNK {
        uuid id PK
        uuid page_id FK
        uuid document_id FK
        text chunk_type
        text section_path
        text content
        text contextual_header
        jsonb bboxes
        vector_1024 embedding
        int token_count
    }
    QUERY_LOG {
        uuid id PK
        text question
        jsonb plan
        text answer
        jsonb grounding
        float latency_ms
        float cost_usd
        timestamptz created_at
    }
    CITATION {
        uuid query_id FK
        uuid chunk_id FK
        int rank
    }
    EVAL_RUN {
        uuid id PK
        text config_name
        jsonb config
        text git_sha
        jsonb summary_metrics
        timestamptz created_at
    }
    EVAL_RESULT {
        uuid id PK
        uuid run_id FK
        int financebench_id
        text predicted_answer
        bool correct
        float page_recall_at_5
        float citation_precision
        float latency_ms
        float cost_usd
    }
```

- Indexes: HNSW on `chunk.embedding` (`vector_cosine_ops`), B-tree on `document(company_slug, fiscal_year, doc_type)` and `chunk(document_id)`.
- Security: enable RLS on all tables. The browser never connects to Postgres directly; all access goes through FastAPI (service role) or Next.js server routes.
- `EVAL_RUN` and `EVAL_RESULT` feed the public **eval dashboard** in the UI, which shows the results directly.

---

## 6. Query pipeline

```mermaid
flowchart TD
    Q["Question"] --> QP["Query planner (Fireworks LLM, JSON schema)"]
    QP --> RES["Resolve company + period + doc type → candidate document_ids"]
    RES --> HYB
    QP -->|"sub-queries"| HYB

    subgraph HYB["Hybrid retrieval (per sub-query, restricted to candidate docs)"]
        B["bm25s top-50 (document mask)"]
        D["pgvector top-50 (WHERE document_id IN …)"]
        B --> F["RRF fusion (k = 60)"]
        D --> F
    end

    F --> RR["Fireworks rerank → top-8"]
    RR --> G["Generator: answer with [cN] citations + calculation expressions"]
    G --> V{"Validator"}
    V -->|"pass"| OUT["Stream answer + citations"]
    V -->|"fail"| RETRY["One retry with feedback, else 'insufficient evidence'"]
```

### 6.1 Query planner
```python
class QueryPlan(BaseModel):
    companies: list[str]            # free text, resolved against COMPANY with fuzzy match
    fiscal_years: list[int]
    doc_types: list[DocType] | None
    sub_queries: list[str]          # split for multi-period or multi-metric questions
    needs_calculation: bool         # ratios, growth, margins
```
- Most FinanceBench questions name the company and fiscal year, so resolving them to document IDs is the biggest single retrieval improvement. **Measure it as its own metric** (document resolution accuracy).
- If resolution fails, fall back to searching the whole corpus.

### 6.2 Retrieval details
- **Asymmetric embeddings:** queries are embedded with an instruction such as `Instruct: Given a question about a company's financial filing, retrieve passages that answer it\nQuery: {q}`. Chunks are embedded as plain text.
- **Reciprocal Rank Fusion:**

$$
\text{RRF}(d) = \sum_{r \in \{\text{bm25},\,\text{dense}\}} \frac{1}{60 + \text{rank}_r(d)}
$$

- The reranker sees the context header plus the chunk content.

### 6.3 Generation and validation
- Context is passed as numbered blocks `[c1]…[c8]`. Every factual sentence must cite at least one, and the output must match a JSON schema: `{answer, citations[], calculations[], insufficient_evidence}`.
- **Calculator tool:** FinanceBench has many `metrics-generated` questions, such as ratios and margins. The LLM writes expressions over the cited values, e.g. `capex / revenue`. Python evaluates them safely, and the steps are shown in the answer.
- **Validator:**
  1. Every `[cN]` must refer to a block that was actually provided.
  2. Every number in the answer must appear in a cited chunk (after normalizing units and signs, e.g. `$1.2B` ≈ `1,200 (in millions)`) or come from a calculation.
  3. If either check fails, retry once with the error as feedback; otherwise return `insufficient_evidence`.

---

## 7. API (FastAPI)

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/ask` | `{question, filters?}` → SSE: `plan`, `token`, `citations`, `done` events |
| `GET` | `/v1/documents` | List ingested filings (filter by company, year, type) |
| `GET` | `/v1/documents/{id}/pdf` | Short-lived signed Storage URL for the PDF |
| `GET` | `/v1/chunks/{id}` | Chunk content, page number, normalized bboxes |
| `GET` | `/v1/queries/{id}` | Shareable saved answer |
| `GET` | `/v1/eval/runs` and `/v1/eval/runs/{id}` | Eval dashboard data |
| `GET` | `/healthz` | Health check |

`done` event example:
```json
{
  "answer": "Adobe's FY2017 capital expenditure was $178.1M [c1], about 2.4% of revenue [c1][c3].",
  "citations": [{"id": "c1", "document_id": "…", "page_number": 54,
                 "bboxes": [{"x": 0.08, "y": 0.41, "w": 0.84, "h": 0.06}]}],
  "calculations": [{"expr": "178.1 / 7301.5", "result": 0.0244}],
  "grounding": {"numbers": 3, "grounded": 3},
  "latency_ms": 3120, "cost_usd": 0.0032
}
```
*(The example numbers are illustrative only.)*

---

## 8. Next.js application

```mermaid
flowchart LR
    subgraph Vercel["Next.js (App Router)"]
        ASK["/ask: chat + streaming answer"]
        VIEW["Citation side panel: react-pdf page + bbox overlay"]
        DOCS["/documents: filing library"]
        EV["/eval: runs, metrics, per-question drill-down"]
        PROXY["Route handlers (/api/*) proxy to FastAPI"]
    end
    ASK --> PROXY
    VIEW --> PROXY
    DOCS --> PROXY
    EV --> PROXY
    PROXY --> FASTAPI["FastAPI"]
```

- **Proxy pattern:** the browser only talks to Next.js route handlers. Those handlers add the backend token and apply rate limits, so no keys reach the client.
- **Citation UX:** clicking `[c1]` opens the PDF at `page_number` and draws a highlight box from the 0–1 bboxes on top of the rendered page.
- **Eval dashboard:** shows the ablation table, metric charts across runs, and a per-question view (question, gold answer, predicted answer, evidence page vs. retrieved pages). This is the most convincing page for a recruiter.

---

## 9. FinanceBench evaluation protocol

### 9.1 Settings
| Setting | Description | Role |
|---|---|---|
| **Shared corpus** (headline) | All documents in one index. The system must find the right filing itself | Realistic, compares directly with the paper's 81%-failure baseline |
| Single document | Retrieval restricted to the gold `doc_name` | Upper bound for retrieval within one filing |
| Oracle | Gold `evidence_text_full_page` given as context | Upper bound for generation (isolates LLM reasoning) |

### 9.2 Metrics
| Metric | How |
|---|---|
| **Document resolution accuracy** | Planner's candidate docs include the gold `doc_name` |
| **Page Recall@k, MRR** | Gold evidence page among the top-k chunks' pages. **Convert `evidence_page_num` (0-based) to 1-based** |
| **Answer correctness** | Judge LLM compares the prediction with `answer` + `justification`. Labels: correct / incorrect / refused. Numbers within ±1% count as correct |
| **Citation precision** | Judge: does each cited chunk support the sentence citing it? |
| **Numeric grounding rate** | From the validator |
| **Refusal rate** | Reported separately (the FinanceBench paper counts refusals as failures) |
| **Cost/query, p50/p95 latency** | From Langfuse traces |

Report results broken down by `question_type` (`metrics-generated`, `domain-relevant`, `novel-generated`).

> [!TIP]
> **Check your judge.** Hand-label ~30 predictions and report how often the judge agrees with you. That one number makes the whole eval far more credible.

### 9.3 Ablations (README + dashboard)
| Config | Doc res. | Recall@5 | Correct | Cit. prec. | \$/query |
|---|---|---|---|---|---|
| BM25 only, fixed-size chunks | | | | | |
| Dense only | | | | | |
| Hybrid RRF | | | | | |
| + structure-aware chunks | | | | | |
| + query planner (doc resolution) | | | | | |
| + rerank | | | | | |
| + calculator + validator | | | | | |
| Generator A vs. B (Fireworks models) | | | | | |

---

## 10. Project structure

```text
llamaindex-ocaria/
├── cloud/parser/parsedoc.py          # existing DocumentParser
├── analyst/                          # Python backend package
│   ├── config.py                     # pydantic-settings
│   ├── providers/fireworks.py        # chat, embeddings, rerank (OpenAI SDK + base_url)
│   ├── ingest/
│   │   ├── financebench.py           # questions + doc registry from repo
│   │   ├── estimate.py               # local page counts → cost estimate
│   │   ├── pipeline.py               # dedup → parse → store → chunk → embed
│   │   └── chunker.py
│   ├── store/{db.py, storage.py, bm25_index.py}
│   ├── retrieve/{planner.py, hybrid.py, rerank.py}
│   ├── generate/{answer.py, calculator.py, validator.py}
│   └── api/main.py                   # FastAPI
├── eval/
│   ├── run_eval.py                   # --setting shared|single|oracle --config <name>
│   ├── judge.py
│   └── metrics.py
├── supabase/migrations/              # schema, pgvector, indexes, RLS
├── web/                              # Next.js app
├── data/financebench/                # cloned/downloaded dataset (gitignored PDFs)
├── tests/
└── .github/workflows/ci.yml
```

---

## 11. Deployment

```mermaid
flowchart LR
    U["Browser"] --> V["Vercel: Next.js"]
    V --> R["Render / Fly.io: FastAPI container"]
    R --> S[("Supabase: Postgres + pgvector + Storage")]
    R --> FW["Fireworks: LLM, embeddings, rerank"]
    R -.-> LF["Langfuse"]
    GH["GitHub Actions"] -->|"tests + eval smoke"| R
```

- The public demo uses the **pre-ingested FinanceBench corpus**, with uploads turned off. That limits parsing costs.
- Rate limiting in the Next.js proxy, plus spending limits on Fireworks and LlamaCloud.

---

## 12. Milestones

| # | Milestone | Deliverable |
|---|---|---|
| **M0** | Setup + estimate | Supabase schema migration, `.env` config, FinanceBench download, **page-count cost report** |
| **M1** | Ingestion | 5-document pilot, then full corpus: parse → chunk → embed → index, re-runnable |
| **M2** | Retrieval + retrieval eval | Planner, hybrid, rerank. Doc resolution + Recall@k on all 150 questions |
| **M3** | Generation + answer eval | Cited answers, calculator, validator, judge. First full ablation table |
| **M4** | API | FastAPI with SSE, query logging, eval endpoints |
| **M5** | Next.js UI | Chat, citation PDF viewer with highlights, eval dashboard |
| **M6** | Ship | Deploy, README (architecture, results, demo GIF), CI with eval smoke test |
| **M7** | Stretch | Earnings decks (e.g. Uber) with chart parsing, EDGAR ingestion, multi-quarter comparisons |

Evaluation starts at M2, so every later change is measured as it's made.

---

## 13. Pitfalls checklist
- [ ] Request `dimensions=1024` on every embedding call (HNSW 2,000-dimension limit, and dimensions must match).
- [ ] Convert FinanceBench `evidence_page_num` from 0-based to 1-based before comparing.
- [ ] Use a judge from a different model family than the generator, and check it against hand labels.
- [ ] Never send `SUPABASE_SERVICE_ROLE_KEY` or `FIREWORKS_API_KEY` to the browser.
- [ ] Gitignore FinanceBench PDFs and the raw parse JSON. Commit only scripts and results.
- [ ] Run the page-count estimate and 5-document pilot before parsing the full corpus.

---

## 14. Resume bullets (fill in after measuring)
- *Built a financial-filings Q&A system with page- and region-level citations: hybrid BM25 + dense retrieval (RRF), Fireworks-hosted Qwen3 embeddings and reranker, a structure-aware chunker, and a numeric grounding validator.*
- *Evaluated on FinanceBench in the shared-corpus setting: **X%** answer accuracy and **Y%** evidence-page Recall@5, compared with the 81% failure rate the paper reported for its GPT-4-Turbo shared-store baseline. Judge agreement with hand labels: **Z%**.*
- *Ran ablations across chunking, retrieval, reranking and model choice. Cut cost to **\$C** per query with p95 latency of **T s**.*
- *Shipped with Next.js, FastAPI, Supabase (pgvector) and GitHub Actions, including a public eval dashboard.*
