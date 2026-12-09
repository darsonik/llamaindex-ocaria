# M2 Retrieval Ablation Summary (shared setting)

| Config | Questions | Doc Res. (Narrow) | Recall@1 | Recall@3 | Recall@5 | Recall@8 | MRR | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | 10 | 0.0% | 30.0% | 50.0% | 50.0% | 60.0% | 0.379 | 71 | 262 |
| `dense_only` | 10 | 0.0% | 35.0% | 60.0% | 65.0% | 75.0% | 0.539 | 795 | 1465 |
| `hybrid_rrf` | 10 | 0.0% | 50.0% | 75.0% | 75.0% | 75.0% | 0.617 | 668 | 1029 |
| `hybrid_planner` | 10 | 70.0% | 60.0% | 80.0% | 90.0% | 90.0% | 0.825 | 5114 | 8796 |
| `hybrid_planner_rerank` | 10 | 70.0% | 55.0% | 95.0% | 100.0% | 100.0% | 0.800 | 7288 | 10417 |
