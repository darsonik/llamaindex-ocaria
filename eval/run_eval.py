"""FinanceBench M2 retrieval & ablation evaluation runner."""

import argparse
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from analyst.config import Settings, get_settings
from analyst.generate import estimate_cost_usd, generate_answer
from analyst.ingest.financebench import FinanceBenchQuestion, load_questions
from analyst.ingest.pipeline import resolve_pilot_doc_names
from analyst.providers.fireworks import FireworksClient
from analyst.retrieve import RetrievalConfig, RetrievedChunk, retrieve_for_question
from analyst.store.bm25_index import BM25Index
from analyst.store.db import (
    fetch_companies_and_documents,
    get_connection,
    insert_eval_results,
    insert_eval_run,
)
from analyst.store.storage import StorageClient
from eval.judge import judge_answer, judge_citations
from eval.metrics import (
    aggregate_answer_metrics,
    aggregate_retrieval_metrics,
    compute_doc_resolution,
    compute_page_metrics,
)

EvalSetting = Literal["shared", "single", "oracle"]
EvalStage = Literal["retrieval", "full"]

RETRIEVAL_PRESETS: dict[str, RetrievalConfig] = {
    "bm25_only": RetrievalConfig(use_planner=False, mode="bm25", use_rerank=False),
    "dense_only": RetrievalConfig(use_planner=False, mode="dense", use_rerank=False),
    "hybrid_rrf": RetrievalConfig(use_planner=False, mode="hybrid", use_rerank=False),
    "hybrid_planner": RetrievalConfig(use_planner=True, mode="hybrid", use_rerank=False),
    "hybrid_planner_rerank": RetrievalConfig(use_planner=True, mode="hybrid", use_rerank=True),
}

GENERATION_PRESETS: dict[str, dict[str, Any]] = {
    "m3_no_calc_val": {
        "retrieval": RETRIEVAL_PRESETS["hybrid_planner_rerank"],
        "use_calculator": False,
        "use_validator": False,
    },
    "m3_full": {
        "retrieval": RETRIEVAL_PRESETS["hybrid_planner_rerank"],
        "use_calculator": True,
        "use_validator": True,
    },
}


def _get_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except (subprocess.SubprocessError, OSError):
        return None


def _load_bm25_index(
    settings: Settings,
    local_dir: Path = Path("output/bm25s_index"),
) -> BM25Index:
    if (local_dir / "chunk_meta.json").is_file():
        return BM25Index.load_local(local_dir)
    storage = StorageClient(settings)
    return BM25Index.download_from_storage(storage, local_dir)


def _filter_eval_questions(
    questions: Sequence[FinanceBenchQuestion],
    ingested_doc_names: set[str],
    *,
    pilot_only: bool,
) -> list[FinanceBenchQuestion]:
    allowed_names = set(ingested_doc_names)
    if pilot_only:
        estimate_path = Path("output/m0_cost_estimate.json")
        if estimate_path.is_file():
            report = json.loads(estimate_path.read_text(encoding="utf-8"))
            pilot_names = {
                str(d["doc_name"]) for d in ((report.get("pilot") or {}).get("documents") or [])
            }
        else:
            pilot_names = set(resolve_pilot_doc_names([]))
        missing = pilot_names - ingested_doc_names
        if missing:
            raise RuntimeError(f"Pilot documents missing from Postgres: {sorted(missing)}")
        allowed_names = pilot_names

    return [q for q in questions if q.doc_name in allowed_names]


def evaluate_config(
    config_name: str,
    config: RetrievalConfig,
    *,
    setting: EvalSetting,
    questions: Sequence[FinanceBenchQuestion],
    companies: Sequence[dict[str, Any]],
    documents: Sequence[dict[str, Any]],
    settings: Settings,
    bm25_index: BM25Index,
    fireworks: FireworksClient,
    save_db: bool = False,
    output_dir: Path = Path("output/eval"),
) -> dict[str, Any]:
    """Run one retrieval preset over `questions` and save JSON (and optional Postgres rows)."""
    doc_id_by_name = {str(d["doc_name"]): str(d["id"]) for d in documents}
    all_doc_names = [str(d["doc_name"]) for d in documents]
    per_question_rows: list[dict[str, Any]] = []

    for q in questions:
        forced_ids = [doc_id_by_name[q.doc_name]] if setting == "single" else None
        with get_connection(settings) as conn:
            out = retrieve_for_question(
                q.question,
                config=config,
                conn=conn,
                bm25_index=bm25_index,
                fireworks=fireworks,
                companies=companies,
                documents=documents,
                forced_document_ids=forced_ids,
            )

        gold_pages = [(ev.doc_name, ev.page_number_1based) for ev in q.evidence]
        page_metrics = compute_page_metrics(out.chunks, gold_pages)

        if setting == "single":
            doc_res = {
                "doc_resolved_includes_gold": True,
                "doc_resolved_narrow": True,
            }
            candidate_docs = [q.doc_name]
            resolution_stage = "single_gold_doc"
        elif out.resolved_plan is not None:
            doc_res = compute_doc_resolution(
                out.resolved_plan.candidate_doc_names,
                q.doc_name,
                used_fallback=out.resolved_plan.used_fallback,
            )
            candidate_docs = out.resolved_plan.candidate_doc_names
            resolution_stage = out.resolved_plan.resolution_stage
        else:
            doc_res = compute_doc_resolution(all_doc_names, q.doc_name, used_fallback=True)
            candidate_docs = all_doc_names
            resolution_stage = "no_planner"

        retrieved_pages = [
            {"doc_name": c.doc_name, "page_number": c.page_number, "chunk_id": c.chunk_id}
            for c in out.chunks
        ]

        per_question_rows.append(
            {
                "financebench_id": q.financebench_id,
                "doc_name": q.doc_name,
                "question_type": q.question_type,
                "question": q.question,
                "gold_pages": [{"doc_name": d, "page_number": p} for d, p in gold_pages],
                "retrieved_pages": retrieved_pages,
                "candidate_doc_names": candidate_docs,
                "resolution_stage": resolution_stage,
                "sub_queries": out.resolved_plan.plan.sub_queries if out.resolved_plan else [q.question],
                "latency_ms": out.latency_ms,
                **doc_res,
                **page_metrics,
            }
        )

    summary_metrics = aggregate_retrieval_metrics(per_question_rows)
    run_payload = {
        "config_name": f"{config_name}__{setting}",
        "preset": config_name,
        "setting": setting,
        "retrieval_config": config.model_dump(),
        "git_sha": _get_git_sha(),
        "summary_metrics": summary_metrics,
        "results": per_question_rows,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"m2_{config_name}_{setting}.json"
    json_path.write_text(json.dumps(run_payload, indent=2), encoding="utf-8")

    if save_db:
        with get_connection(settings) as conn:
            run_id = insert_eval_run(
                conn,
                config_name=f"{config_name}__{setting}",
                config={"setting": setting, **config.model_dump()},
                git_sha=run_payload["git_sha"],
                summary_metrics=summary_metrics,
            )
            db_rows = [
                {
                    "financebench_id": r["financebench_id"],
                    "page_recall_at_5": r["recall_at_5"],
                    "latency_ms": r["latency_ms"],
                }
                for r in per_question_rows
            ]
            insert_eval_results(conn, run_id, db_rows)
            conn.commit()
        run_payload["eval_run_id"] = str(run_id)

    return run_payload


def render_ablation_markdown(runs: Sequence[dict[str, Any]], *, setting: EvalSetting) -> str:
    """Render an ablation comparison Markdown table across completed runs."""
    lines = [
        f"# M2 Retrieval Ablation Summary ({setting} setting)",
        "",
        "| Config | Questions | Doc Res. (Narrow) | Recall@1 | Recall@3 | Recall@5 | Recall@8 | MRR | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        m = run["summary_metrics"]
        narrow = m.get("narrow_doc_resolution_rate")
        narrow_str = f"{narrow * 100:.1f}%" if narrow is not None else "n/a"
        lines.append(
            f"| `{run['preset']}` | {m['question_count']} | {narrow_str} | "
            f"{m['recall_at_1'] * 100:.1f}% | {m['recall_at_3'] * 100:.1f}% | "
            f"{m['recall_at_5'] * 100:.1f}% | {m['recall_at_8'] * 100:.1f}% | "
            f"{m['mrr']:.3f} | {m['p50_latency_ms']:.0f} | {m['p95_latency_ms']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def _build_oracle_chunks(
    question: FinanceBenchQuestion,
    doc_id_by_name: dict[str, str],
) -> list[RetrievedChunk]:
    chunks: list[RetrievedChunk] = []
    for idx, ev in enumerate(question.evidence, start=1):
        text = (ev.evidence_text_full_page or ev.evidence_text).strip()
        if not text:
            continue
        chunks.append(
            RetrievedChunk(
                chunk_id=f"oracle-{question.financebench_id}-{idx}",
                document_id=doc_id_by_name.get(ev.doc_name, ev.doc_name),
                doc_name=ev.doc_name,
                company_slug=question.company.lower(),
                doc_type="ORACLE",
                page_number=ev.page_number_1based,
                chunk_type="text",
                section_path="Oracle Gold Page",
                contextual_header=f"[{question.company} | {ev.doc_name} | p.{ev.page_number_1based} | Oracle]",
                content=text,
            )
        )
    return chunks


def evaluate_full_config(
    config_name: str,
    preset: dict[str, Any],
    *,
    setting: EvalSetting,
    questions: Sequence[FinanceBenchQuestion],
    companies: Sequence[dict[str, Any]],
    documents: Sequence[dict[str, Any]],
    settings: Settings,
    bm25_index: BM25Index,
    fireworks: FireworksClient,
    save_db: bool = False,
    output_dir: Path = Path("output/eval"),
) -> dict[str, Any]:
    """Run retrieval + cited generation + offline judge over `questions`."""
    retrieval_cfg: RetrievalConfig = preset["retrieval"]
    use_calculator = bool(preset["use_calculator"])
    use_validator = bool(preset["use_validator"])
    doc_id_by_name = {str(d["doc_name"]): str(d["id"]) for d in documents}
    all_doc_names = [str(d["doc_name"]) for d in documents]
    per_question_rows: list[dict[str, Any]] = []
    total_questions = len(questions)

    for idx, q in enumerate(questions, start=1):
        gold_pages = [(ev.doc_name, ev.page_number_1based) for ev in q.evidence]

        if setting == "oracle":
            chunks = _build_oracle_chunks(q, doc_id_by_name)
            retrieval_latency_ms = 0.0
            planner_cost_usd = 0.0
            doc_res = {"doc_resolved_includes_gold": True, "doc_resolved_narrow": True}
            candidate_docs = [q.doc_name]
            resolution_stage = "oracle_gold_page"
            sub_queries = [q.question]
        else:
            forced_ids = [doc_id_by_name[q.doc_name]] if setting == "single" else None
            with get_connection(settings) as conn:
                out = retrieve_for_question(
                    q.question,
                    config=retrieval_cfg,
                    conn=conn,
                    bm25_index=bm25_index,
                    fireworks=fireworks,
                    companies=companies,
                    documents=documents,
                    forced_document_ids=forced_ids,
                )
            chunks = out.chunks
            retrieval_latency_ms = out.latency_ms
            planner_cost_usd = estimate_cost_usd(
                int(out.planner_usage.get("prompt_tokens", 0)),
                int(out.planner_usage.get("completion_tokens", 0)),
            )
            if setting == "single":
                doc_res = {"doc_resolved_includes_gold": True, "doc_resolved_narrow": True}
                candidate_docs = [q.doc_name]
                resolution_stage = "single_gold_doc"
            elif out.resolved_plan is not None:
                doc_res = compute_doc_resolution(
                    out.resolved_plan.candidate_doc_names,
                    q.doc_name,
                    used_fallback=out.resolved_plan.used_fallback,
                )
                candidate_docs = out.resolved_plan.candidate_doc_names
                resolution_stage = out.resolved_plan.resolution_stage
            else:
                doc_res = compute_doc_resolution(all_doc_names, q.doc_name, used_fallback=True)
                candidate_docs = all_doc_names
                resolution_stage = "no_planner"
            sub_queries = out.resolved_plan.plan.sub_queries if out.resolved_plan else [q.question]

        page_metrics = compute_page_metrics(chunks, gold_pages)
        generated = generate_answer(
            q.question,
            chunks,
            fireworks,
            use_calculator=use_calculator,
            use_validator=use_validator,
        )

        ans_judgment, _ = judge_answer(
            q.question,
            q.answer,
            q.justification,
            generated.answer,
            insufficient_evidence=generated.insufficient_evidence,
            fireworks=fireworks,
        )
        chunk_lookup = {c.chunk_id: c for c in chunks}
        cit_judgment, _ = judge_citations(
            generated.answer,
            generated.citations,
            chunk_lookup,
            fireworks=fireworks,
        )

        total_latency_ms = round(retrieval_latency_ms + generated.latency_ms, 2)
        total_cost_usd = round(planner_cost_usd + generated.cost_usd, 6)
        print(
            f"[eval:full]   [{idx}/{total_questions}] {q.financebench_id} | "
            f"label={ans_judgment.label} cit={cit_judgment.citation_precision:.2f} "
            f"grounded={generated.grounding.grounding_rate:.2f} "
            f"retried={generated.retried} ({total_latency_ms:.0f}ms)",
            flush=True,
        )

        per_question_rows.append(
            {
                "financebench_id": q.financebench_id,
                "doc_name": q.doc_name,
                "question_type": q.question_type,
                "question": q.question,
                "gold_answer": q.answer,
                "gold_justification": q.justification,
                "gold_pages": [{"doc_name": d, "page_number": p} for d, p in gold_pages],
                "retrieved_pages": [
                    {"doc_name": c.doc_name, "page_number": c.page_number, "chunk_id": c.chunk_id}
                    for c in chunks
                ],
                "candidate_doc_names": candidate_docs,
                "resolution_stage": resolution_stage,
                "sub_queries": sub_queries,
                "predicted_answer": generated.answer,
                "insufficient_evidence": generated.insufficient_evidence,
                "retried": generated.retried,
                "citations": [c.model_dump() for c in generated.citations],
                "calculations": [c.model_dump() for c in generated.calculations],
                "grounding_valid": generated.grounding.valid,
                "grounding_rate": generated.grounding.grounding_rate,
                "grounding_issues": generated.grounding.issues,
                "judge_label": ans_judgment.label,
                "judge_reason": ans_judgment.reason,
                "citation_precision": cit_judgment.citation_precision,
                "citation_judge_reason": cit_judgment.reason,
                "latency_ms": total_latency_ms,
                "cost_usd": total_cost_usd,
                **doc_res,
                **page_metrics,
            }
        )

    summary_metrics = aggregate_answer_metrics(per_question_rows)
    run_payload = {
        "config_name": f"{config_name}__{setting}",
        "preset": config_name,
        "setting": setting,
        "stage": "full",
        "generation_config": {
            "use_calculator": use_calculator,
            "use_validator": use_validator,
            "retrieval": retrieval_cfg.model_dump(),
        },
        "git_sha": _get_git_sha(),
        "summary_metrics": summary_metrics,
        "results": per_question_rows,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"m3_{config_name}_{setting}.json"
    json_path.write_text(json.dumps(run_payload, indent=2), encoding="utf-8")

    if config_name == "m3_full" and setting == "shared":
        sheet = [
            {
                "financebench_id": r["financebench_id"],
                "doc_name": r["doc_name"],
                "question_type": r["question_type"],
                "question": r["question"],
                "gold_answer": r["gold_answer"],
                "gold_justification": r["gold_justification"],
                "predicted_answer": r["predicted_answer"],
                "calculations": r["calculations"],
                "citations": [
                    {"id": c["id"], "doc_name": c["doc_name"], "page_number": c["page_number"]}
                    for c in r["citations"]
                ],
                "judge_label": r["judge_label"],
                "judge_reason": r["judge_reason"],
                "citation_precision": r["citation_precision"],
                "human_label": None,
                "human_notes": "",
            }
            for r in per_question_rows
        ]
        (output_dir / "m3_hand_label_sheet.json").write_text(
            json.dumps(sheet, indent=2),
            encoding="utf-8",
        )

    if save_db:
        with get_connection(settings) as conn:
            run_id = insert_eval_run(
                conn,
                config_name=f"{config_name}__{setting}",
                config={"setting": setting, "stage": "full", **run_payload["generation_config"]},
                git_sha=run_payload["git_sha"],
                summary_metrics=summary_metrics,
            )
            db_rows = [
                {
                    "financebench_id": r["financebench_id"],
                    "predicted_answer": r["predicted_answer"],
                    "correct": r["judge_label"] == "correct",
                    "page_recall_at_5": r["recall_at_5"],
                    "citation_precision": r["citation_precision"],
                    "latency_ms": r["latency_ms"],
                    "cost_usd": r["cost_usd"],
                }
                for r in per_question_rows
            ]
            insert_eval_results(conn, run_id, db_rows)
            conn.commit()
        run_payload["eval_run_id"] = str(run_id)

    return run_payload


def render_full_ablation_markdown(runs: Sequence[dict[str, Any]], *, setting: EvalSetting) -> str:
    """Render an end-to-end M3 ablation Markdown table across completed runs."""
    lines = [
        f"# M3 Generation & Answer Ablation Summary ({setting} setting)",
        "",
        "| Config | Questions | Doc Res. | Recall@5 | Correct | Refused | Cit. Prec. | Grounded | $/query | p50 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        m = run["summary_metrics"]
        narrow = m.get("narrow_doc_resolution_rate")
        narrow_str = f"{narrow * 100:.1f}%" if narrow is not None else "n/a"
        lines.append(
            f"| `{run['preset']}` | {m['question_count']} | {narrow_str} | "
            f"{m['recall_at_5'] * 100:.1f}% | {m['answer_accuracy'] * 100:.1f}% | "
            f"{m['refusal_rate'] * 100:.1f}% | {m['citation_precision'] * 100:.1f}% | "
            f"{m['numeric_grounding_rate'] * 100:.1f}% | ${m['avg_cost_usd']:.5f} | "
            f"{m['p50_latency_ms']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point for M2 retrieval and M3 end-to-end evaluation."""
    parser = argparse.ArgumentParser(description="FinanceBench M2/M3 evaluation runner")
    parser.add_argument(
        "--stage",
        default="retrieval",
        choices=["retrieval", "full"],
        help="Evaluation stage: 'retrieval' (M2) or 'full' (M3 end-to-end + judge)",
    )
    parser.add_argument(
        "--setting",
        default="shared",
        choices=["shared", "single", "oracle"],
        help="Evaluation setting: shared corpus, single gold doc, or oracle full-page evidence",
    )
    parser.add_argument(
        "--config",
        default="all",
        choices=[*RETRIEVAL_PRESETS.keys(), *GENERATION_PRESETS.keys(), "all"],
        help="Preset name or 'all' for the active stage's ablation suite",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Restrict evaluation to the 5-document pilot corpus",
    )
    parser.add_argument(
        "--save-db",
        action="store_true",
        help="Persist eval_run and eval_result rows to Supabase Postgres",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/eval"),
        help="Directory for JSON and Markdown evaluation reports",
    )
    args = parser.parse_args()

    if args.stage == "retrieval" and args.setting == "oracle":
        raise ValueError("--setting oracle requires --stage full")

    settings = get_settings()
    fireworks = FireworksClient(settings)
    bm25_index = _load_bm25_index(settings)
    all_questions = load_questions(settings.financebench_dir)

    if args.stage == "retrieval":
        preset_names = list(RETRIEVAL_PRESETS.keys()) if args.config == "all" else [args.config]
        invalid = [p for p in preset_names if p not in RETRIEVAL_PRESETS]
        if invalid:
            raise ValueError(f"Unknown retrieval preset(s): {invalid}")
    else:
        preset_names = list(GENERATION_PRESETS.keys()) if args.config == "all" else [args.config]
        invalid = [p for p in preset_names if p not in GENERATION_PRESETS]
        if invalid:
            raise ValueError(f"Unknown generation preset(s): {invalid}")

    runs: list[dict[str, Any]] = []

    with get_connection(settings) as conn:
        companies, documents = fetch_companies_and_documents(conn)

    ingested_names = {str(d["doc_name"]) for d in documents}
    questions = _filter_eval_questions(
        all_questions,
        ingested_names,
        pilot_only=args.pilot,
    )
    if not questions:
        raise RuntimeError("No evaluation questions matched the ingested documents.")

    print(
        f"[eval:{args.stage}] Running {len(preset_names)} config(s) in '{args.setting}' setting "
        f"across {len(questions)} questions ({len(documents)} ingested docs)...",
        flush=True,
    )
    for name in preset_names:
        print(f"[eval:{args.stage}] -> {name} ...", flush=True)
        if args.stage == "retrieval":
            run_data = evaluate_config(
                name,
                RETRIEVAL_PRESETS[name],
                setting=args.setting,
                questions=questions,
                companies=companies,
                documents=documents,
                settings=settings,
                bm25_index=bm25_index,
                fireworks=fireworks,
                save_db=args.save_db,
                output_dir=args.output_dir,
            )
            runs.append(run_data)
            m = run_data["summary_metrics"]
            print(
                f"[eval:retrieval]    Recall@5={m['recall_at_5']*100:.1f}% "
                f"MRR={m['mrr']:.3f} "
                f"NarrowDocRes={((m['narrow_doc_resolution_rate'] or 0.0)*100):.1f}% "
                f"p50={m['p50_latency_ms']:.0f}ms",
                flush=True,
            )
        else:
            run_data = evaluate_full_config(
                name,
                GENERATION_PRESETS[name],
                setting=args.setting,
                questions=questions,
                companies=companies,
                documents=documents,
                settings=settings,
                bm25_index=bm25_index,
                fireworks=fireworks,
                save_db=args.save_db,
                output_dir=args.output_dir,
            )
            runs.append(run_data)
            m = run_data["summary_metrics"]
            print(
                f"[eval:full]    Correct={m['answer_accuracy']*100:.1f}% "
                f"Refused={m['refusal_rate']*100:.1f}% "
                f"CitPrec={m['citation_precision']*100:.1f}% "
                f"Grounded={m['numeric_grounding_rate']*100:.1f}% "
                f"Cost=${m['avg_cost_usd']:.5f} "
                f"p50={m['p50_latency_ms']:.0f}ms",
                flush=True,
            )

    if args.stage == "retrieval":
        md_report = render_ablation_markdown(runs, setting=args.setting)
        md_path = args.output_dir / f"m2_ablation_{args.setting}.md"
    else:
        md_report = render_full_ablation_markdown(runs, setting=args.setting)
        md_path = args.output_dir / f"m3_ablation_{args.setting}.md"

    md_path.write_text(md_report, encoding="utf-8")
    print("\n" + md_report)
    print(f"Saved ablation summary to {md_path}")


if __name__ == "__main__":
    main()
