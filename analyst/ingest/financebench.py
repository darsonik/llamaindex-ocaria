"""FinanceBench dataset download, typed schemas, and document metadata registry."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, Field

from analyst.config import get_settings

FINANCEBENCH_REPO_URL = "https://github.com/patronus-ai/financebench.git"

_DOC_NAME_PERIOD_RE = re.compile(
    r"^(?P<company>.+?)_(?P<year>\d{4})(?:Q(?P<quarter>[1-4]))?_(?P<rest>.+)$",
    re.IGNORECASE,
)


class FinanceBenchEvidence(BaseModel):
    """Single gold evidence span inside a FinanceBench question."""

    doc_name: str = Field(validation_alias=AliasChoices("doc_name", "evidence_doc_name"))
    evidence_page_num: int
    evidence_text: str = ""
    evidence_text_full_page: str = ""

    @property
    def page_number_1based(self) -> int:
        """Convert FinanceBench's 0-based `evidence_page_num` to 1-based page numbering."""
        return self.evidence_page_num + 1


class FinanceBenchQuestion(BaseModel):
    """Single question record from `financebench_open_source.jsonl`."""

    financebench_id: str
    company: str
    doc_name: str
    question_type: str
    question_reasoning: str | None = None
    domain_question_num: str | int | None = None
    question: str
    answer: str
    justification: str | None = None
    dataset_subset_label: str | None = None
    evidence: list[FinanceBenchEvidence] = Field(default_factory=list)


class DocumentMeta(BaseModel):
    """Resolved filing metadata for a document in the FinanceBench corpus."""

    doc_name: str
    company_slug: str
    company_name: str
    doc_type: str
    fiscal_year: int | None = None
    fiscal_quarter: int | None = None
    pdf_path: Path
    gics_sector: str | None = None
    doc_link: str | None = None


def _normalize_company_slug(raw_company: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", raw_company.lower()).strip("-")


def _normalize_doc_type(raw_type: str) -> str:
    upper = raw_type.upper()
    if upper.startswith("10K"):
        return "10-K"
    if upper.startswith("10Q"):
        return "10-Q"
    if upper.startswith("8K"):
        return "8-K"
    if "EARNINGS" in upper:
        return "EARNINGS"
    return upper


def parse_doc_name(
    doc_name: str,
    company_name: str | None = None,
    doc_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract normalized company, period, and document type from a FinanceBench `doc_name`."""
    match = _DOC_NAME_PERIOD_RE.match(doc_name.strip())
    if match:
        raw_company = match.group("company")
        fiscal_year = int(match.group("year"))
        quarter_str = match.group("quarter")
        fiscal_quarter = int(quarter_str) if quarter_str else None
        raw_type = match.group("rest")
    else:
        parts = doc_name.strip().split("_")
        raw_company = parts[0] if parts else doc_name
        fiscal_year = None
        fiscal_quarter = None
        raw_type = parts[-1] if len(parts) > 1 else "UNKNOWN"

    info_company = doc_info.get("company") if doc_info else None
    resolved_name = company_name or info_company or raw_company.replace("_", " ").title()
    info_type = doc_info.get("doc_type") if doc_info else None
    doc_type = _normalize_doc_type(str(info_type or raw_type))

    if fiscal_year is None and doc_info and doc_info.get("doc_period"):
        try:
            fiscal_year = int(doc_info["doc_period"])
        except (TypeError, ValueError):
            fiscal_year = None

    return {
        "company_slug": _normalize_company_slug(raw_company),
        "company_name": str(resolved_name),
        "doc_type": doc_type,
        "fiscal_year": fiscal_year,
        "fiscal_quarter": fiscal_quarter,
    }


def download_financebench(target_dir: Path | None = None) -> Path:
    """Clone `patronus-ai/financebench` with depth 1 if not already present."""
    dest = (target_dir or get_settings().financebench_dir).resolve()
    if (dest / "data" / "financebench_open_source.jsonl").is_file() and (dest / "pdfs").is_dir():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    if (dest / ".git").exists():
        return dest

    subprocess.run(
        ["git", "clone", "--depth", "1", FINANCEBENCH_REPO_URL, str(dest)],
        check=True,
    )
    return dest


def load_questions(data_dir: Path | None = None) -> list[FinanceBenchQuestion]:
    """Load all questions from `financebench_open_source.jsonl`."""
    base = data_dir or get_settings().financebench_dir
    jsonl_path = base / "data" / "financebench_open_source.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"FinanceBench questions file not found: {jsonl_path}")

    questions: list[FinanceBenchQuestion] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(FinanceBenchQuestion.model_validate_json(line))
    return questions


def load_document_info(data_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load `financebench_document_information.jsonl` keyed by `doc_name`."""
    base = data_dir or get_settings().financebench_dir
    info_path = base / "data" / "financebench_document_information.jsonl"
    if not info_path.is_file():
        return {}

    mapping: dict[str, dict[str, Any]] = {}
    for line in info_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if "doc_name" in row:
                mapping[str(row["doc_name"])] = row
    return mapping


def load_document_registry(
    data_dir: Path | None = None,
) -> tuple[list[DocumentMeta], list[str]]:
    """Build the deduplicated corpus registry for all filings referenced by the questions."""
    base = data_dir or get_settings().financebench_dir
    questions = load_questions(base)
    doc_info_map = load_document_info(base)
    pdfs_dir = base / "pdfs"

    pdf_lookup: dict[str, Path] = {}
    if pdfs_dir.is_dir():
        for pdf_file in pdfs_dir.glob("*.pdf"):
            pdf_lookup[pdf_file.stem] = pdf_file

    company_by_doc: dict[str, str] = {}
    referenced_names: set[str] = set()
    for q in questions:
        referenced_names.add(q.doc_name)
        company_by_doc.setdefault(q.doc_name, q.company)
        for ev in q.evidence:
            referenced_names.add(ev.doc_name)
            company_by_doc.setdefault(ev.doc_name, q.company)

    resolved: list[DocumentMeta] = []
    missing: list[str] = []
    for doc_name in sorted(referenced_names):
        pdf_path = pdf_lookup.get(doc_name)
        if pdf_path is None:
            missing.append(doc_name)
            continue
        info = doc_info_map.get(doc_name)
        parsed = parse_doc_name(
            doc_name,
            company_name=company_by_doc.get(doc_name),
            doc_info=info,
        )
        resolved.append(
            DocumentMeta(
                doc_name=doc_name,
                company_slug=parsed["company_slug"],
                company_name=parsed["company_name"],
                doc_type=parsed["doc_type"],
                fiscal_year=parsed["fiscal_year"],
                fiscal_quarter=parsed["fiscal_quarter"],
                pdf_path=pdf_path,
                gics_sector=info.get("gics_sector") if info else None,
                doc_link=info.get("doc_link") if info else None,
            )
        )

    return resolved, missing


def main() -> None:
    """CLI entry point to download FinanceBench and inspect registry counts."""
    parser = argparse.ArgumentParser(description="FinanceBench dataset downloader & registry")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Clone patronus-ai/financebench if not already present",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override dataset directory")
    args = parser.parse_args()

    data_dir = args.data_dir or get_settings().financebench_dir
    if args.download:
        data_dir = download_financebench(data_dir)
        print(f"FinanceBench dataset ready at: {data_dir}")

    questions = load_questions(data_dir)
    docs, missing = load_document_registry(data_dir)
    print(f"Loaded {len(questions)} questions referencing {len(docs)} PDFs ({len(missing)} missing).")
    if missing:
        print(f"Missing PDFs: {missing}")


if __name__ == "__main__":
    main()
