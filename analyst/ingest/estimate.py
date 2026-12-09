"""Zero-API-cost local page-count and LlamaCloud parsing cost estimator (M0)."""

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

from pypdf import PdfReader

from analyst.config import get_settings
from analyst.ingest.financebench import DocumentMeta, load_document_registry, load_questions

LLAMACLOUD_TIER_CREDITS_PER_PAGE: dict[str, int] = {
    "fast": 1,
    "cost_effective": 3,
    "agentic": 10,
    "agentic_plus": 45,
}

CREDIT_USD_RATES: dict[str, float] = {
    "pro_1_25_per_1k": 1.25 / 1000.0,
    "payg_1_50_per_1k": 1.50 / 1000.0,
}

FREE_MONTHLY_CREDITS = 10_000


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a local file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def count_pdf_pages(file_path: Path) -> int:
    """Count pages in a local PDF without making any network or parsing API calls."""
    reader = PdfReader(str(file_path))
    return len(reader.pages)


def calculate_tier_costs(total_pages: int) -> dict[str, dict[str, float | int]]:
    """Compute credits and USD estimates per LlamaCloud parsing tier for `total_pages`."""
    estimates: dict[str, dict[str, float | int]] = {}
    for tier, credits_per_page in LLAMACLOUD_TIER_CREDITS_PER_PAGE.items():
        total_credits = total_pages * credits_per_page
        billable_credits = max(0, total_credits - FREE_MONTHLY_CREDITS)
        estimates[tier] = {
            "credits_per_page": credits_per_page,
            "total_credits": total_credits,
            "fits_in_free_tier": total_credits <= FREE_MONTHLY_CREDITS,
            "gross_usd_at_1_25": round(total_credits * CREDIT_USD_RATES["pro_1_25_per_1k"], 2),
            "gross_usd_at_1_50": round(total_credits * CREDIT_USD_RATES["payg_1_50_per_1k"], 2),
            "net_after_free_usd_at_1_50": round(
                billable_credits * CREDIT_USD_RATES["payg_1_50_per_1k"], 2
            ),
        }
    return estimates


def select_pilot_documents(
    records: Sequence[dict[str, Any]],
    *,
    count: int = 5,
) -> list[dict[str, Any]]:
    """Deterministically select a representative pilot subset across document types and sizes."""
    if len(records) <= count:
        return list(records)

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_type[rec["doc_type"]].append(rec)
    for grouped_records in by_type.values():
        grouped_records.sort(key=lambda r: (r["page_count"], r["doc_name"]))

    # Pick the shortest representative from each available non-10K type first, then 10-K quartiles.
    for doc_type in ("EARNINGS", "8-K", "10-Q"):
        candidates = by_type.get(doc_type, [])
        if candidates and len(selected) < count:
            pick = candidates[0]
            selected.append(pick)
            seen.add(pick["doc_name"])

    ten_ks = [r for r in by_type.get("10-K", []) if r["doc_name"] not in seen]
    if ten_ks:
        # Pick smallest 10-K and median-sized 10-K to sample realistic long filings cheaply.
        for idx in (0, len(ten_ks) // 2):
            if len(selected) >= count:
                break
            pick = ten_ks[idx]
            if pick["doc_name"] not in seen:
                selected.append(pick)
                seen.add(pick["doc_name"])

    if len(selected) < count:
        remaining = sorted(
            (r for r in records if r["doc_name"] not in seen),
            key=lambda r: (r["page_count"], r["doc_name"]),
        )
        for pick in remaining:
            if len(selected) >= count:
                break
            selected.append(pick)
            seen.add(pick["doc_name"])

    return selected


def build_estimate_report(
    docs: Sequence[DocumentMeta],
    *,
    question_count: int,
    missing_docs: Sequence[str] = (),
) -> dict[str, Any]:
    """Count pages for `docs` and produce the full M0 cost report dictionary."""
    records: list[dict[str, Any]] = []
    for doc in docs:
        page_count = count_pdf_pages(doc.pdf_path)
        sha256 = compute_sha256(doc.pdf_path)
        records.append(
            {
                "doc_name": doc.doc_name,
                "company_slug": doc.company_slug,
                "company_name": doc.company_name,
                "doc_type": doc.doc_type,
                "fiscal_year": doc.fiscal_year,
                "fiscal_quarter": doc.fiscal_quarter,
                "page_count": page_count,
                "sha256": sha256,
                "pdf_bytes": doc.pdf_path.stat().st_size,
            }
        )

    page_counts = [r["page_count"] for r in records]
    total_pages = sum(page_counts)

    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"documents": 0, "pages": 0})
    for r in records:
        by_type[r["doc_type"]]["documents"] += 1
        by_type[r["doc_type"]]["pages"] += r["page_count"]

    pilot_docs = select_pilot_documents(records, count=5)
    pilot_pages = sum(d["page_count"] for d in pilot_docs)

    return {
        "question_count": question_count,
        "document_count": len(records),
        "missing_documents": list(missing_docs),
        "page_stats": {
            "total_pages": total_pages,
            "min_pages": min(page_counts) if page_counts else 0,
            "median_pages": float(median(page_counts)) if page_counts else 0.0,
            "max_pages": max(page_counts) if page_counts else 0,
            "mean_pages": round(total_pages / len(records), 1) if records else 0.0,
        },
        "by_doc_type": dict(sorted(by_type.items())),
        "full_corpus_estimates": calculate_tier_costs(total_pages),
        "pilot": {
            "document_count": len(pilot_docs),
            "total_pages": pilot_pages,
            "documents": pilot_docs,
            "estimates": calculate_tier_costs(pilot_pages),
        },
        "documents": sorted(records, key=lambda r: (-r["page_count"], r["doc_name"])),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format the M0 cost estimate dictionary as readable Markdown."""
    stats = report["page_stats"]
    lines = [
        "# FinanceBench M0 Page-Count & LlamaCloud Cost Estimate",
        "",
        f"- **Questions:** {report['question_count']}",
        (
            f"- **Unique referenced PDFs:** {report['document_count']} "
            f"(missing: {len(report['missing_documents'])})"
        ),
        f"- **Total pages:** {stats['total_pages']:,}",
        (
            f"- **Pages/doc:** min `{stats['min_pages']}`, median `{stats['median_pages']:.0f}`, "
            f"mean `{stats['mean_pages']}`, max `{stats['max_pages']}`"
        ),
        "",
        "## Breakdown by Document Type",
        "",
        "| Doc Type | Documents | Pages |",
        "|---|---:|---:|",
    ]
    for doc_type, counts in report["by_doc_type"].items():
        lines.append(f"| {doc_type} | {counts['documents']} | {counts['pages']:,} |")

    lines.extend(
        [
            "",
            "## Full-Corpus LlamaCloud Tier Estimates",
            "",
            (
                f"*Assumes {FREE_MONTHLY_CREDITS:,} free monthly credits; gross USD shown at "
                "`$1.25/1k` (Pro) and `$1.50/1k` (PAYG).*"
            ),
            "",
            "| Tier | Credits/Page | Total Credits | Fits 10k Free? | Gross USD ($1.25/1k) | Gross USD ($1.50/1k) | Net after 10k free ($1.50/1k) |",
            "|---|---:|---:|:---:|---:|---:|---:|",
        ]
    )
    for tier, est in report["full_corpus_estimates"].items():
        lines.append(
            f"| `{tier}` | {est['credits_per_page']} | {est['total_credits']:,} | "
            f"{'Yes' if est['fits_in_free_tier'] else 'No'} | "
            f"${est['gross_usd_at_1_25']:.2f} | ${est['gross_usd_at_1_50']:.2f} | "
            f"${est['net_after_free_usd_at_1_50']:.2f} |"
        )

    pilot = report["pilot"]
    lines.extend(
        [
            "",
            f"## 5-Document Pilot Selection ({pilot['total_pages']:,} total pages)",
            "",
            "| Doc Name | Type | Pages |",
            "|---|---|---:|",
        ]
    )
    for d in pilot["documents"]:
        lines.append(f"| `{d['doc_name']}` | {d['doc_type']} | {d['page_count']} |")

    pilot_ce = pilot["estimates"]["cost_effective"]
    pilot_ag = pilot["estimates"]["agentic"]
    lines.extend(
        [
            "",
            (
                f"- Pilot `cost_effective`: **{pilot_ce['total_credits']:,} credits** "
                f"(${pilot_ce['gross_usd_at_1_50']:.2f} gross)"
            ),
            (
                f"- Pilot `agentic`: **{pilot_ag['total_credits']:,} credits** "
                f"(${pilot_ag['gross_usd_at_1_50']:.2f} gross)"
            ),
            "",
            "## Largest 10 Filings",
            "",
            "| Doc Name | Type | Pages |",
            "|---|---|---:|",
        ]
    )
    for d in report["documents"][:10]:
        lines.append(f"| `{d['doc_name']}` | {d['doc_type']} | {d['page_count']} |")

    return "\n".join(lines) + "\n"


def estimate_corpus(
    data_dir: Path | None = None,
    *,
    output_dir: Path = Path("output"),
) -> dict[str, Any]:
    """Run local page counting across FinanceBench and save JSON + Markdown reports."""
    base = data_dir or get_settings().financebench_dir
    questions = load_questions(base)
    docs, missing = load_document_registry(base)
    report = build_estimate_report(
        docs,
        question_count=len(questions),
        missing_docs=missing,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "m0_cost_estimate.json"
    md_path = output_dir / "m0_cost_estimate.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    """CLI entry point for the M0 zero-API-cost page count and parsing cost report."""
    parser = argparse.ArgumentParser(description="M0 FinanceBench local page-count cost estimator")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override FinanceBench dir")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Report output dir")
    args = parser.parse_args()

    report = estimate_corpus(args.data_dir, output_dir=args.output_dir)
    print(render_markdown_report(report))
    print(
        f"Saved JSON report to {args.output_dir / 'm0_cost_estimate.json'} "
        f"and Markdown report to {args.output_dir / 'm0_cost_estimate.md'}."
    )


if __name__ == "__main__":
    main()
