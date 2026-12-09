# FinanceBench M0 Page-Count & LlamaCloud Cost Estimate

- **Questions:** 150
- **Unique referenced PDFs:** 84 (missing: 0)
- **Total pages:** 12,013
- **Pages/doc:** min `4`, median `128`, mean `143.0`, max `549`

## Breakdown by Document Type

| Doc Type | Documents | Pages |
|---|---:|---:|
| 10-K | 64 | 10,757 |
| 10-Q | 8 | 906 |
| 8-K | 6 | 248 |
| EARNINGS | 6 | 102 |

## Full-Corpus LlamaCloud Tier Estimates

*Assumes 10,000 free monthly credits; gross USD shown at `$1.25/1k` (Pro) and `$1.50/1k` (PAYG).*

| Tier | Credits/Page | Total Credits | Fits 10k Free? | Gross USD ($1.25/1k) | Gross USD ($1.50/1k) | Net after 10k free ($1.50/1k) |
|---|---:|---:|:---:|---:|---:|---:|
| `fast` | 1 | 12,013 | No | $15.02 | $18.02 | $3.02 |
| `cost_effective` | 3 | 36,039 | No | $45.05 | $54.06 | $39.06 |
| `agentic` | 10 | 120,130 | No | $150.16 | $180.19 | $165.19 |
| `agentic_plus` | 45 | 540,585 | No | $675.73 | $810.88 | $795.88 |

## 5-Document Pilot Selection (255 total pages)

| Doc Name | Type | Pages |
|---|---|---:|
| `ULTABEAUTY_2023Q4_EARNINGS` | EARNINGS | 9 |
| `FOOTLOCKER_2022_8K_dated-2022-05-20` | 8-K | 4 |
| `BESTBUY_2024Q2_10Q` | 10-Q | 30 |
| `NETFLIX_2015_10K` | 10-K | 72 |
| `GENERALMILLS_2019_10K` | 10-K | 140 |

- Pilot `cost_effective`: **765 credits** ($1.15 gross)
- Pilot `agentic`: **2,550 credits** ($3.83 gross)

## Largest 10 Filings

| Doc Name | Type | Pages |
|---|---|---:|
| `PEPSICO_2021_10K` | 10-K | 549 |
| `PEPSICO_2022_10K` | 10-K | 503 |
| `CVSHEALTH_2018_10K` | 10-K | 392 |
| `JPMORGAN_2022_10K` | 10-K | 382 |
| `AMERICANWATERWORKS_2022_10K` | 10-K | 306 |
| `WALMART_2018_10K` | 10-K | 304 |
| `AMERICANEXPRESS_2022_10K` | 10-K | 260 |
| `AES_2022_10K` | 10-K | 257 |
| `3M_2022_10K` | 10-K | 252 |
| `MGMRESORTS_2022_10K` | 10-K | 220 |
