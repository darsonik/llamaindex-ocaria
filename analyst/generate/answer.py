"""Cited answer generation with calculator execution and grounding validation."""

import json
import time
from collections.abc import Sequence

from pydantic import BaseModel, Field

from analyst.generate.calculator import (
    CalculationResult,
    CalculationSpec,
    evaluate_calculations,
)
from analyst.generate.validator import GroundingReport, extract_citation_ids, validate_answer
from analyst.providers.fireworks import FireworksClient
from analyst.retrieve.hybrid import RetrievedChunk

_DEFAULT_PRICE_PER_1M_INPUT_USD = 0.90
_DEFAULT_PRICE_PER_1M_OUTPUT_USD = 0.90

_GENERATOR_SYSTEM_PROMPT = """You are a precise financial-filings analyst.
Answer the user's question concisely and accurately using ONLY the provided context blocks [c1]...[cN].

Rules:
1. Every factual sentence in `answer` MUST include at least one inline citation tag like [c1] or [c1][c3].
2. Populate `citations` with the list of cited IDs (e.g. ["c1", "c3"]). Never cite an ID that was not provided.
3. For any arithmetic (ratios, margins, averages, growth rates, percentages, differences, or multi-step formulas like Cash Conversion Cycle), emit explicit steps in `calculations`:
   - `label`: short identifier (e.g. "DIO", "DSO", "DPO", "CCC", "ebitda_margin")
   - `expr`: valid Python arithmetic expression using exact numbers from the chunks (or prior calculation labels). Allowed functions: abs, round, min, max.
   - `description`: brief explanation of the step.
4. Ensure every number in `answer` either appears directly in a cited chunk (same value after unit/sign normalization) or equals a result in `calculations`.
5. Fiscal calendar convention: Companies on 52/53-week calendars often label a 12-month period ending in January (e.g. Jan 28, 2023) as "fiscal 2022" while questions may refer to it as "FY2023". Use the matching period's figures and briefly note the company's fiscal year label instead of refusing.
6. Only set `insufficient_evidence` to true if the provided context genuinely lacks the facts needed to answer."""


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    model: str = "",
) -> float:
    """Estimate USD cost for a Fireworks chat call from token counts."""
    _ = model  # Placeholder for model-specific rate overrides if added later.
    cost = (
        prompt_tokens * _DEFAULT_PRICE_PER_1M_INPUT_USD
        + completion_tokens * _DEFAULT_PRICE_PER_1M_OUTPUT_USD
    ) / 1_000_000.0
    return round(cost, 6)


class DraftAnswer(BaseModel):
    """Structured JSON output produced by the generator LLM."""

    answer: str
    citations: list[str] = Field(default_factory=list)
    calculations: list[CalculationSpec] = Field(default_factory=list)
    insufficient_evidence: bool = False


class CitedChunk(BaseModel):
    """UI-ready citation metadata mapped from a `[cN]` tag."""

    id: str
    chunk_id: str
    document_id: str
    doc_name: str
    page_number: int
    bboxes: list[dict[str, float]] = Field(default_factory=list)
    section_path: str = ""
    snippet: str = ""


class GeneratedAnswer(BaseModel):
    """Final validated answer payload with citations, calculations, and telemetry."""

    answer: str
    citations: list[CitedChunk] = Field(default_factory=list)
    calculations: list[CalculationResult] = Field(default_factory=list)
    grounding: GroundingReport
    insufficient_evidence: bool = False
    retried: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    cost_usd: float = 0.0
    latency_ms: float = 0.0


def format_context_blocks(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered `[c1]...[cN]` context blocks."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = chunk.contextual_header or f"[{chunk.doc_name} | p.{chunk.page_number}]"
        blocks.append(f"[c{idx}] {header}\n{chunk.content}")
    return "\n\n".join(blocks)


def _merge_usage(u1: dict[str, int], u2: dict[str, int]) -> dict[str, int]:
    return {
        "prompt_tokens": int(u1.get("prompt_tokens", 0)) + int(u2.get("prompt_tokens", 0)),
        "completion_tokens": int(u1.get("completion_tokens", 0))
        + int(u2.get("completion_tokens", 0)),
        "total_tokens": int(u1.get("total_tokens", 0)) + int(u2.get("total_tokens", 0)),
    }


def _map_cited_chunks(
    cited_ids: Sequence[str],
    chunks: Sequence[RetrievedChunk],
) -> list[CitedChunk]:
    by_tag = {f"c{idx}": chunk for idx, chunk in enumerate(chunks, start=1)}
    mapped: list[CitedChunk] = []
    seen: set[str] = set()
    for cid in cited_ids:
        norm = cid.lower()
        if norm in by_tag and norm not in seen:
            seen.add(norm)
            ch = by_tag[norm]
            mapped.append(
                CitedChunk(
                    id=norm,
                    chunk_id=ch.chunk_id,
                    document_id=ch.document_id,
                    doc_name=ch.doc_name,
                    page_number=ch.page_number,
                    bboxes=ch.bboxes,
                    section_path=ch.section_path,
                    snippet=ch.content[:300],
                )
            )
    return mapped


def _build_retry_feedback(
    draft: DraftAnswer,
    calculations: Sequence[CalculationResult],
    grounding: GroundingReport,
) -> str:
    calc_lines = [
        f"- {c.label}: {c.expr} => {c.result if c.error is None else f'ERROR: {c.error}'}"
        for c in calculations
    ]
    calc_block = "\n".join(calc_lines) if calc_lines else "(none)"
    issue_block = "\n".join(f"- {issue}" for issue in grounding.issues)
    return (
        "Your previous draft failed citation/numeric grounding validation.\n"
        f"Validation issues:\n{issue_block}\n\n"
        f"Python calculator results for your expressions:\n{calc_block}\n\n"
        f"Previous draft JSON:\n{json.dumps(draft.model_dump(), ensure_ascii=False)}\n\n"
        "Please fix all issues: use only valid [cN] tags from the provided context, "
        "ensure every factual sentence is cited, ensure calculation inputs come directly from cited chunks, "
        "and ensure numbers in `answer` match the cited chunks or exact Python calculator results."
    )


def generate_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    fireworks: FireworksClient,
    *,
    use_calculator: bool = True,
    use_validator: bool = True,
    model: str | None = None,
) -> GeneratedAnswer:
    """Generate a cited answer from `chunks`, optionally executing calculations and validating."""
    started = time.perf_counter()
    target_model = model or fireworks.settings.fireworks_llm_model

    if not chunks:
        return GeneratedAnswer(
            answer="Insufficient evidence: no passages were retrieved.",
            citations=[],
            calculations=[],
            grounding=GroundingReport(valid=True),
            insufficient_evidence=True,
            retried=False,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            cost_usd=0.0,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    context_text = format_context_blocks(chunks)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _GENERATOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Question: {question}\n\nContext:\n{context_text}",
        },
    ]

    draft, total_usage = fireworks.chat_json(
        messages,
        DraftAnswer,
        model=target_model,
        temperature=0.0,
    )
    calculations = evaluate_calculations(draft.calculations) if use_calculator else []
    grounding = validate_answer(
        draft.answer,
        draft.citations,
        chunks,
        calculations,
        question=question,
        insufficient_evidence=draft.insufficient_evidence,
    )

    retried = False
    if use_validator and not draft.insufficient_evidence and not grounding.valid:
        retried = True
        feedback = _build_retry_feedback(draft, calculations, grounding)
        retry_messages = [
            *messages,
            {"role": "assistant", "content": draft.model_dump_json()},
            {"role": "user", "content": feedback},
        ]
        draft, retry_usage = fireworks.chat_json(
            retry_messages,
            DraftAnswer,
            model=target_model,
            temperature=0.0,
        )
        total_usage = _merge_usage(total_usage, retry_usage)
        calculations = evaluate_calculations(draft.calculations) if use_calculator else []
        grounding = validate_answer(
            draft.answer,
            draft.citations,
            chunks,
            calculations,
            question=question,
            insufficient_evidence=draft.insufficient_evidence,
        )

    cost_usd = estimate_cost_usd(
        total_usage.get("prompt_tokens", 0),
        total_usage.get("completion_tokens", 0),
        model=target_model,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    if draft.insufficient_evidence or (use_validator and not grounding.valid):
        final_text = (
            draft.answer
            if draft.insufficient_evidence and draft.answer.strip()
            else "Insufficient evidence in the retrieved filings to verify a grounded answer."
        )
        return GeneratedAnswer(
            answer=final_text,
            citations=[],
            calculations=calculations,
            grounding=grounding,
            insufficient_evidence=True,
            retried=retried,
            usage=total_usage,
            cost_usd=cost_usd,
            latency_ms=elapsed_ms,
        )

    cited_tags = extract_citation_ids(draft.answer) or [
        cid.strip().lower() for cid in draft.citations if cid and cid.strip()
    ]
    cited_chunks = _map_cited_chunks(cited_tags, chunks)

    return GeneratedAnswer(
        answer=draft.answer,
        citations=cited_chunks,
        calculations=calculations,
        grounding=grounding,
        insufficient_evidence=False,
        retried=retried,
        usage=total_usage,
        cost_usd=cost_usd,
        latency_ms=elapsed_ms,
    )
