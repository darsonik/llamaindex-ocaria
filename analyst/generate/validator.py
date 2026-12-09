"""Citation validity and numeric grounding validator for generated financial answers."""

import math
import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from analyst.generate.calculator import CalculationResult
from analyst.retrieve.hybrid import RetrievedChunk

_CITATION_RE = re.compile(r"\[(c\d+)\]", re.IGNORECASE)
_FILING_TYPE_RE = re.compile(r"\b(?:10|8|20|40)-[KQ]\b|\b(?:10|8)[KQ]\b", re.IGNORECASE)
_QUARTER_RE = re.compile(r"\bQ[1-4]\b", re.IGNORECASE)
_FISCAL_YEAR_RE = re.compile(r"\b(?:FY|fiscal(?:\s+year)?)\s*\d{2,4}(?:\s*Q[1-4])?\b", re.IGNORECASE)
_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:,\s*\d{4})?\b",
    re.IGNORECASE,
)
_ISO_OR_SLASH_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_STRUCTURAL_REF_RE = re.compile(
    r"\b(?:Item|Note|Part|Section|Exhibit|Table|Figure|Page|p\.)\s*\d+(?:\.\d+)?\b"
    r"|\b\d{1,2}-week\b|\b\d+\s+weeks?\b",
    re.IGNORECASE,
)
_PAREN_NUMBER_RE = re.compile(
    r"\$?\s*\(\s*\$?\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit_in>%|percent|thousand|million|billion|trillion|[KMBT]))?\s*\)"
    r"(?:\s*(?P<unit_out>%|percent|thousand|million|billion|trillion|[KMBT])(?![A-Za-z0-9_]))?",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<sign>[-+])?\s*\$?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>%|percent|thousand|million|billion|trillion|[KMBT])(?![A-Za-z0-9_]))?",
    re.IGNORECASE,
)

_UNIT_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "trillion": 1e12,
}

_UNIT_SCALES: tuple[float, ...] = (1.0, 1e3, 1e6, 1e9, 1e12, 1e-3, 1e-6, 1e-9, 1e-12)
_FORMULA_CONSTANTS: tuple[float, ...] = (
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    12.0,
    52.0,
    53.0,
    100.0,
    360.0,
    365.0,
    1000.0,
)


class GroundingReport(BaseModel):
    """Validation outcome for citations, numeric grounding, and calculations."""

    valid: bool
    cited_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    missing_citations: bool = False
    numbers_total: int = 0
    numbers_grounded: int = 0
    grounding_rate: float = 1.0
    ungrounded_numbers: list[str] = Field(default_factory=list)
    ungrounded_calc_inputs: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


def extract_citation_ids(text: str) -> list[str]:
    """Extract unique `[cN]` citation IDs in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_RE.finditer(text):
        cid = match.group(1).lower()
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def _strip_structural_tokens(text: str) -> str:
    cleaned = _CITATION_RE.sub(" ", text)
    cleaned = _FILING_TYPE_RE.sub(" ", cleaned)
    cleaned = _QUARTER_RE.sub(" ", cleaned)
    cleaned = _FISCAL_YEAR_RE.sub(" ", cleaned)
    cleaned = _MONTH_DATE_RE.sub(" ", cleaned)
    cleaned = _ISO_OR_SLASH_DATE_RE.sub(" ", cleaned)
    cleaned = _STRUCTURAL_REF_RE.sub(" ", cleaned)
    return cleaned


def _parse_scaled_number(num_str: str, unit_str: str | None, *, negative: bool) -> tuple[float, bool]:
    base = float(num_str.replace(",", ""))
    if negative:
        base = -base
    unit = (unit_str or "").strip().lower()
    if unit in ("%", "percent"):
        return base, True
    multiplier = _UNIT_MULTIPLIERS.get(unit, 1.0)
    return base * multiplier, False


def extract_numeric_tokens(
    text: str,
    *,
    ignore_structural: bool = True,
) -> list[tuple[str, float, bool]]:
    """Extract `(raw_token, scaled_value, is_percent)` tuples from text."""
    working = _strip_structural_tokens(text) if ignore_structural else _CITATION_RE.sub(" ", text)
    tokens: list[tuple[str, float, bool]] = []

    def _collect_paren(match: re.Match[str]) -> str:
        raw = match.group(0).strip()
        unit = match.group("unit_in") or match.group("unit_out")
        val, is_pct = _parse_scaled_number(match.group("num"), unit, negative=True)
        tokens.append((raw, val, is_pct))
        return " "

    working = _PAREN_NUMBER_RE.sub(_collect_paren, working)

    for match in _NUMBER_RE.finditer(working):
        raw = match.group(0).strip()
        num_str = match.group("num")
        unit = match.group("unit")
        sign = match.group("sign")
        val, is_pct = _parse_scaled_number(num_str, unit, negative=(sign == "-"))

        if (
            ignore_structural
            and not is_pct
            and not unit
            and "$" not in raw
            and "," not in num_str
            and "." not in num_str
            and sign is None
            and 1990 <= val <= 2035
        ):
            continue

        tokens.append((raw, val, is_pct))

    return tokens


def numbers_match(
    val_a: float,
    is_pct_a: bool,
    val_b: float,
    is_pct_b: bool,
    *,
    rel_tol: float = 0.015,
    abs_tol: float = 0.05,
) -> bool:
    """Compare two numbers after normalizing unit scales, percentages, and signs."""
    if not (math.isfinite(val_a) and math.isfinite(val_b)):
        return False

    mag_a = abs(val_a)
    mag_b = abs(val_b)

    def _close_unscaled(x: float, y: float) -> bool:
        return abs(x - y) <= max(abs_tol, rel_tol * max(abs(x), abs(y)))

    def _close_scaled(x: float, y: float) -> bool:
        denom = max(abs(x), abs(y))
        return denom > 0.0 and abs(x - y) <= rel_tol * denom

    if is_pct_a or is_pct_b:
        if _close_unscaled(mag_a, mag_b):
            return True
        candidates_a = (mag_a, mag_a * 100.0, mag_a / 100.0)
        candidates_b = (mag_b, mag_b * 100.0, mag_b / 100.0)
        return any(_close_scaled(ca, cb) for ca in candidates_a for cb in candidates_b)

    if _close_unscaled(mag_a, mag_b):
        return True
    return any(_close_scaled(mag_a * scale, mag_b) for scale in _UNIT_SCALES if scale != 1.0)


def _is_grounded(
    value: float,
    is_pct: bool,
    pool: Sequence[tuple[float, bool]],
) -> bool:
    return any(numbers_match(value, is_pct, ref_val, ref_pct) for ref_val, ref_pct in pool)


def validate_answer(
    answer: str,
    declared_citations: Sequence[str],
    chunks: Sequence[RetrievedChunk],
    calculations: Sequence[CalculationResult],
    *,
    question: str = "",
    insufficient_evidence: bool = False,
) -> GroundingReport:
    """Validate `[cN]` citation IDs, calculation inputs, and numeric grounding in `answer`."""
    valid_id_map = {f"c{idx}": chunk for idx, chunk in enumerate(chunks, start=1)}

    answer_cids = extract_citation_ids(answer)
    declared_norm = [cid.strip().lower() for cid in declared_citations if cid and cid.strip()]

    all_referenced: list[str] = []
    for cid in [*answer_cids, *declared_norm]:
        if cid not in all_referenced:
            all_referenced.append(cid)

    invalid_citations = [cid for cid in all_referenced if cid not in valid_id_map]
    valid_answer_cids = [cid for cid in answer_cids if cid in valid_id_map]

    if insufficient_evidence:
        issues = (
            [f"Invalid citation ID(s): {invalid_citations}"] if invalid_citations else []
        )
        return GroundingReport(
            valid=len(invalid_citations) == 0,
            cited_ids=valid_answer_cids,
            invalid_citations=invalid_citations,
            missing_citations=False,
            numbers_total=0,
            numbers_grounded=0,
            grounding_rate=1.0,
            issues=issues,
        )

    missing_citations = len(valid_answer_cids) == 0

    source_chunks = (
        [valid_id_map[cid] for cid in valid_answer_cids]
        if valid_answer_cids
        else list(chunks)
    )
    chunk_pool: list[tuple[float, bool]] = []
    for ch in source_chunks:
        for _, val, is_pct in extract_numeric_tokens(ch.content, ignore_structural=False):
            chunk_pool.append((val, is_pct))

    question_pool = [
        (val, is_pct)
        for _, val, is_pct in extract_numeric_tokens(question, ignore_structural=True)
    ]
    constants_pool = [(c, False) for c in _FORMULA_CONSTANTS]

    calc_input_pool = [*chunk_pool, *question_pool, *constants_pool]
    ungrounded_calc_inputs: list[str] = []
    calc_errors: list[str] = []
    calc_result_pool: list[tuple[float, bool]] = []

    for calc in calculations:
        if calc.error is not None or calc.result is None:
            calc_errors.append(f"Calculation '{calc.label}' failed: {calc.error}")
            continue
        calc_result_pool.append((calc.result, False))
        for raw, val, is_pct in extract_numeric_tokens(calc.expr, ignore_structural=False):
            if not _is_grounded(val, is_pct, calc_input_pool):
                ungrounded_calc_inputs.append(f"{calc.label}:{raw}")

    answer_pool = [*chunk_pool, *question_pool, *calc_result_pool]
    answer_numbers = extract_numeric_tokens(answer, ignore_structural=True)
    ungrounded_numbers = [
        raw
        for raw, val, is_pct in answer_numbers
        if not (
            (not is_pct and val in _FORMULA_CONSTANTS)
            or _is_grounded(val, is_pct, answer_pool)
        )
    ]

    numbers_total = len(answer_numbers)
    numbers_grounded = numbers_total - len(ungrounded_numbers)
    grounding_rate = 1.0 if numbers_total == 0 else round(numbers_grounded / numbers_total, 4)

    issues: list[str] = []
    if invalid_citations:
        issues.append(f"Invalid citation ID(s): {invalid_citations}")
    if missing_citations:
        issues.append("Answer must include at least one valid [cN] citation.")
    if calc_errors:
        issues.extend(calc_errors)
    if ungrounded_calc_inputs:
        issues.append(f"Ungrounded calculation input(s): {ungrounded_calc_inputs}")
    if ungrounded_numbers:
        issues.append(f"Ungrounded number(s) in answer: {ungrounded_numbers}")

    valid = (
        not invalid_citations
        and not missing_citations
        and not calc_errors
        and not ungrounded_calc_inputs
        and not ungrounded_numbers
    )

    return GroundingReport(
        valid=valid,
        cited_ids=valid_answer_cids,
        invalid_citations=invalid_citations,
        missing_citations=missing_citations,
        numbers_total=numbers_total,
        numbers_grounded=numbers_grounded,
        grounding_rate=grounding_rate,
        ungrounded_numbers=ungrounded_numbers,
        ungrounded_calc_inputs=ungrounded_calc_inputs,
        issues=issues,
    )
