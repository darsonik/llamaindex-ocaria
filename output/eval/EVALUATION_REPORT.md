# FinanceBench Pilot Evaluation Report (M0–M3)

**Scope:** 5-Document Pilot Corpus (255 pages, 1,171 chunks) · 10 FinanceBench Open-Source Questions · 9 Evaluation Runs

> [!IMPORTANT]
> In the realistic **shared-corpus** setting, our full pipeline (`m3_full`) reached **100.0% evidence-page Recall@5**, **80.0% answer accuracy**, **0.0% refusals**, **100.0% citation precision**, and **100.0% numeric grounding** at **\$0.00577 per query**, compared with the **90.0% Oracle upper bound** (when gold pages are handed directly to the generator).

---

## 1. Pilot Corpus & Model Stack

### 1.1 Ingested Filings (5-Document Pilot)

| Document | Type | Pages | Chunks | Pilot Questions |
|---|---|---:|---:|---:|
| `ULTABEAUTY_2023Q4_EARNINGS` | `EARNINGS` | 9 | 34 | 4 (`novel-generated`) |
| `FOOTLOCKER_2022_8K_dated-2022-05-20` | `8-K` | 4 | 17 | 1 (`novel-generated`) |
| `BESTBUY_2024Q2_10Q` | `10-Q` | 30 | 174 | 3 (`novel-generated`) |
| `NETFLIX_2015_10K` | `10-K` | 72 | 308 | 1 (`metrics-generated`) |
| `GENERALMILLS_2019_10K` | `10-K` | 140 | 638 | 1 (`metrics-generated`) |
| **Total** | | **255** | **1,171** *(268 table, 903 text)* | **10** *(8 novel, 2 metrics)* |

### 1.2 Pipeline Configuration

| Layer | Choice |
|---|---|
| Parsing | LlamaCloud `cost_effective` tier (`expand=["markdown", "items"]`, no screenshots) |
| Chunking | Structure-aware heading stack (`section_path`), intact/row-split tables, normalized `[0, 1]` bboxes |
| Sparse retrieval | `bm25s` top-50 with document-ID masking (`weight_mask`) |
| Dense retrieval | Fireworks `qwen3-embedding-8b` (`dimensions=1024`), Supabase `pgvector` HNSW cosine (`iterative_scan=relaxed_order`) |
| Fusion & Rerank | Reciprocal Rank Fusion (`k=60`) → Fireworks `qwen3-reranker-8b` top-8 |
| Generator LLM | Fireworks `qwen4-max` (`temperature=0.0`, strict JSON schema) + safe AST calculator + grounding validator |
| Offline Judge LLM | Cross-family Fireworks `glm-5p3` (`eval/judge.py` only; never in request path) |

---

## 2. Evaluation Pipeline Architecture

```mermaid
flowchart LR
    Q["FinanceBench Question"] --> SET{"Eval Setting"}
    SET -->|"shared"| PL["Query Planner + Doc Resolver"]
    SET -->|"single"| GOLD_DOC["Pin Gold Filing"]
    SET -->|"oracle"| GOLD_PG["Gold Full-Page Evidence"]

    PL --> HYB["Hybrid Retrieval (bm25s + pgvector, RRF k=60)"]
    GOLD_DOC --> HYB
    HYB --> RR["Fireworks Rerank (top-8)"]

    RR --> GEN["Generator (qwen4-max) + AST Calculator"]
    GOLD_PG --> GEN
    GEN --> VAL["Citation + Numeric Grounding Validator"]
    VAL -->|"1 retry on failure"| GEN
    VAL --> JUDGE["Cross-Family Judge (glm-5p3): Accuracy + Citation Precision"]
    JUDGE --> OUT["Postgres (eval_run / eval_result) + JSON / MD Reports"]
```

---

## 3. M2 Retrieval Ablations (6 Runs)

### 3.1 Summary Table

| Setting | Config | Questions | Narrow Doc Res. | Recall@1 | Recall@3 | Recall@5 | Recall@8 | MRR | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared` | `bm25_only` | 10 | 0.0% | 30.0% | 50.0% | 50.0% | 60.0% | 0.379 | 71 | 262 |
| `shared` | `dense_only` | 10 | 0.0% | 35.0% | 60.0% | 65.0% | 75.0% | 0.539 | 795 | 1,465 |
| `shared` | `hybrid_rrf` | 10 | 0.0% | 50.0% | 75.0% | 75.0% | 75.0% | 0.617 | 668 | 1,029 |
| `shared` | `hybrid_planner` | 10 | 70.0% | 60.0% | 80.0% | 90.0% | 90.0% | 0.825 | 5,114 | 8,796 |
| `shared` | `hybrid_planner_rerank` | 10 | 70.0% | 55.0% | 95.0% | **100.0%** | **100.0%** | 0.800 | 7,288 | 10,417 |
| `single` | `hybrid_planner_rerank` | 10 | 100.0% | 60.0% | 100.0% | **100.0%** | **100.0%** | **0.850** | 7,014 | 9,341 |

> [!NOTE]
> Three of the 10 pilot questions (`financebench_id_00288`, `00822`, `00601`) omit the company name from the question text and intentionally fall back to whole-corpus search (`whole_corpus_fallback`). Every question that named a company (7/7) resolved narrowly to the exact gold filing (`100.0%` inclusive doc resolution).

### 3.2 Retrieval Quality Progression (Recall@5 % and MRR × 100)

```mermaid
xychart-beta
    title "M2 Retrieval Quality Progression (Bars: Recall@5 %, Line: MRR x 100)"
    x-axis ["BM25", "Dense", "Hybrid RRF", "+Planner", "+Rerank", "Single Upper"]
    y-axis "Score (%)" 0 --> 105
    bar [50.0, 65.0, 75.0, 90.0, 100.0, 100.0]
    line [37.9, 53.9, 61.7, 82.5, 80.0, 85.0]
```

### 3.3 Median Retrieval Latency (p50 ms)

```mermaid
xychart-beta
    title "M2 Median Retrieval Latency (p50 ms)"
    x-axis ["BM25", "Dense", "Hybrid RRF", "+Planner", "+Rerank", "Single Upper"]
    y-axis "Latency (ms)" 0 --> 8000
    bar [71, 795, 668, 5114, 7288, 7014]
```

---

## 4. M3 End-to-End Generation & Judge Evaluation (3 Runs)

### 4.1 Summary Table

| Setting | Config | Doc Res. | Recall@5 | Correct | Refused | Cit. Prec. | Grounded | Avg Cost | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared` | `m3_no_calc_val` | 70.0% | 100.0% | 80.0% | 0.0% | 95.0% | 83.7% | \$0.00616 | 20,582 | 53,012 |
| `shared` | `m3_full` | 70.0% | 100.0% | 80.0% | 0.0% | **100.0%** | **100.0%** | \$0.00577 | 19,536 | 50,691 |
| `oracle` | `m3_full` | 100.0% | 100.0% | **90.0%** | 0.0% | **100.0%** | **100.0%** | \$0.00271 | 11,509 | 18,577 |

### 4.2 Answer Correctness vs. Numeric Grounding (%)

```mermaid
xychart-beta
    title "M3 Quality Metrics (Bars: Grounded %, Line: Answer Correct %)"
    x-axis ["No Calc/Val (shared)", "Full Pipeline (shared)", "Full Pipeline (oracle)"]
    y-axis "Percentage (%)" 0 --> 105
    bar [83.7, 100.0, 100.0]
    line [80.0, 80.0, 90.0]
```

### 4.3 Cost per Query (milli-USD) vs. Median Latency (seconds)

```mermaid
xychart-beta
    title "M3 Efficiency (Bars: Median Latency s, Line: Cost in milli-USD)"
    x-axis ["No Calc/Val (shared)", "Full Pipeline (shared)", "Full Pipeline (oracle)"]
    y-axis "Value (seconds / milli-USD)" 0 --> 25
    bar [20.58, 19.54, 11.51]
    line [6.16, 5.77, 2.71]
```

*(In milli-USD: `6.16` = \$0.00616/query, `5.77` = \$0.00577/query, `2.71` = \$0.00271/query.)*

### 4.4 Breakdown by `question_type`

| Question Type | Count | Shared `m3_full` Correct | Oracle `m3_full` Correct | Shared `m3_full` Cit. Prec. | Shared `m3_full` Grounded |
|---|---:|---:|---:|---:|---:|
| `novel-generated` | 8 | 87.5% (7/8) | 100.0% (8/8) | 100.0% | 100.0% |
| `metrics-generated` | 2 | 50.0% (1/2) | 50.0% (1/2) | 100.0% | 100.0% |

---

## 5. Per-Question Pilot Drill-Down

| FinanceBench ID | Filing | Type | Resolution (`shared`) | Recall@5 | `no_calc_val` | `m3_full` (`shared`) | `m3_full` (`oracle`) | Cit. Prec. (`m3_full`) | Grounded (`m3_full`) |
|---|---|---|---|---:|---|---|---|---:|---:|
| `financebench_id_00288` | `BESTBUY_2024Q2_10Q` | `novel` | `whole_corpus_fallback` | 100% | correct | correct | correct | 100% | 100% |
| `financebench_id_00460` | `BESTBUY_2024Q2_10Q` | `novel` | `company+year+type` | 100% | correct | correct | correct | 100% | 100% |
| `financebench_id_01902` | `BESTBUY_2024Q2_10Q` | `novel` | `company+year+type` | 100% | incorrect | incorrect | correct | 100% | 100% |
| `financebench_id_00822` | `FOOTLOCKER_2022_8K...` | `novel` | `whole_corpus_fallback` | 100% | correct | correct | correct | 100% | 100% |
| `financebench_id_04103` | `GENERALMILLS_2019_10K` | `metrics` | `company+year+type` | 100% | correct | correct | correct | 100% | 100% |
| `financebench_id_04458` | `NETFLIX_2015_10K` | `metrics` | `company+year+type` | 100% | incorrect | incorrect | incorrect | 100% | 100% |
| `financebench_id_00601` | `ULTABEAUTY_2023Q4_EARNINGS` | `novel` | `whole_corpus_fallback` | 100% | correct | correct | correct | 100% | 100% |
| `financebench_id_00603` | `ULTABEAUTY_2023Q4_EARNINGS` | `novel` | `company+year` | 100% | correct | correct | correct *(retried)* | 100% | 100% |
| `financebench_id_00605` | `ULTABEAUTY_2023Q4_EARNINGS` | `novel` | `company+year+type` | 100% | correct | correct | correct | 100% | 100% |
| `financebench_id_00606` | `ULTABEAUTY_2023Q4_EARNINGS` | `novel` | `company+year` | 100% | correct | correct | correct | 100% | 100% |

---

## 6. Key Findings & Error Analysis

1. **Planner + Reranker drove retrieval from 50% to 100% Recall@5:** Combining `bm25s` + `pgvector` RRF lifted Recall@5 from `50.0%` (`bm25_only`) / `65.0%` (`dense_only`) to `75.0%`. Adding the LLM query planner pushed Recall@5 to `90.0%` (`MRR = 0.825`), and adding `qwen3-reranker-8b` achieved `100.0%` Recall@5 (`95.0%` Recall@3).
2. **Calculator + Validator eliminated ungrounded numbers without triggering false refusals:** Enabling the AST calculator and grounding validator improved citation precision from `95.0%` to `100.0%` and numeric grounding from `83.7%` to `100.0%` while keeping refusals at `0.0%` (and self-correcting a grounding issue on `financebench_id_00603` via single retry in Oracle).
3. **Diagnosis of the 2 Shared-Corpus Misses:**
   - `financebench_id_01902` (*Best Buy top-performing domestic category in Q2 FY2024*): In `shared`, the model answered **Computing and Mobile Phones** (highest absolute revenue at `\$3,674M`), whereas the gold answer cited **Entertainment** (highest YoY growth at `9%`). In `oracle`, with the full page context intact, the model answered correctly.
   - `financebench_id_04458` (*Netflix FY2015 unadjusted EBITDA % margin*): Failed in both `shared` and `oracle` because the generator summed streaming + DVD content amortization (`\$3,405,382K + \$79,380K`) with PP&E D&A (`\$62,283K`), yielding `56.83%`, whereas FinanceBench's gold answer uses only PP&E & intangibles D&A (`\$62,283K`), yielding `5.4%`.

---

## 7. Next Steps

- Complete human verification on the 10 predictions in `output/eval/m3_hand_label_sheet.json` to report judge-vs-human agreement.
- Implement **M4 (FastAPI)** (`analyst/api/main.py`) with SSE streaming (`/v1/ask`), PDF/chunk/query endpoints, and `/v1/eval/runs` backed by the persisted Postgres `eval_run` and `eval_result` tables.
- Optionally refine the generator prompt with an explicit EBITDA D&A convention note (distinguishing PP&E D&A from content-asset amortization) and re-run M3 to verify improvement on `financebench_id_04458`.
