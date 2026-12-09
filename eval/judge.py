"""Offline cross-family LLM judge for FinanceBench answer correctness and citation precision."""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel

from analyst.generate.answer import CitedChunk
from analyst.providers.fireworks import FireworksClient
from analyst.retrieve.hybrid import RetrievedChunk

_ANSWER_JUDGE_SYSTEM_PROMPT = """You are an impartial FinanceBench evaluation judge.
Compare `predicted_answer` against `gold_answer` and `gold_justification` for the given `question`.

Output JSON with `label` ("correct" | "incorrect" | "refused") and `reason`:
- "refused": predicted_answer refuses to answer, claims insufficient information, or declines to give a conclusion.
- "correct": predicted_answer reaches the same conclusion / factual answer as gold_answer.
  Numeric tolerance: numeric values within +/-1% of gold_answer count as correct (including equivalent unit/percentage formatting such as 5.4% vs 0.054, -3.7 vs -3.70, or $1,577M vs $1.577B).
  Ignore inline citation markers like [c1] and brief fiscal-calendar clarifications if the answer matches gold_answer.
- "incorrect": predicted_answer contradicts gold_answer, misses the required fact, or is outside +/-1%."""

_CITATION_JUDGE_SYSTEM_PROMPT = """You are an impartial citation-verification judge.
Given `predicted_answer` and the cited passages [c1]...[cK] referenced by it, determine how many of the provided cited chunks actually support the sentence(s) that cite them.

Output JSON with:
- `supported_citations`: integer count (0 to total_citations) of cited chunks that genuinely support the claims citing them.
- `total_citations`: exact number of cited chunks evaluated.
- `citation_precision`: float in [0.0, 1.0].
- `reason`: brief explanation."""


class AnswerJudgment(BaseModel):
    """Correctness grade assigned by the offline judge LLM."""

    label: Literal["correct", "incorrect", "refused"]
    reason: str


class CitationJudgment(BaseModel):
    """Citation precision grade assigned by the offline judge LLM."""

    supported_citations: int
    total_citations: int
    citation_precision: float
    reason: str


def _resolve_judge_model(fireworks: FireworksClient, judge_model: str | None) -> str:
    resolved = judge_model or fireworks.settings.fireworks_judge_model
    if not resolved:
        raise ValueError("FIREWORKS_JUDGE_MODEL must be set for offline evaluation.")
    return resolved


def judge_answer(
    question: str,
    gold_answer: str,
    gold_justification: str | None,
    predicted_answer: str,
    *,
    insufficient_evidence: bool,
    fireworks: FireworksClient,
    judge_model: str | None = None,
) -> tuple[AnswerJudgment, dict[str, int]]:
    """Grade `predicted_answer` against `gold_answer` using the cross-family judge model."""
    if insufficient_evidence:
        return (
            AnswerJudgment(label="refused", reason="Model returned insufficient_evidence."),
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )

    target_model = _resolve_judge_model(fireworks, judge_model)
    messages = [
        {"role": "system", "content": _ANSWER_JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Gold Answer: {gold_answer}\n\n"
                f"Gold Justification: {gold_justification or '(none)'}\n\n"
                f"Predicted Answer: {predicted_answer}"
            ),
        },
    ]
    return fireworks.chat_json(messages, AnswerJudgment, model=target_model, temperature=0.0)


def judge_citations(
    predicted_answer: str,
    cited_chunks: Sequence[CitedChunk],
    chunk_lookup: Mapping[str, RetrievedChunk],
    *,
    fireworks: FireworksClient,
    judge_model: str | None = None,
) -> tuple[CitationJudgment, dict[str, int]]:
    """Grade whether each cited chunk supports the sentence(s) citing it."""
    total = len(cited_chunks)
    if total == 0:
        return (
            CitationJudgment(
                supported_citations=0,
                total_citations=0,
                citation_precision=0.0,
                reason="No citations provided.",
            ),
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )

    target_model = _resolve_judge_model(fireworks, judge_model)
    passage_blocks: list[str] = []
    for cited in cited_chunks:
        chunk = chunk_lookup.get(cited.chunk_id)
        body = (
            f"{chunk.contextual_header}\n{chunk.content}".strip()
            if chunk is not None
            else cited.snippet
        )
        passage_blocks.append(f"[{cited.id}] (doc={cited.doc_name}, p.{cited.page_number})\n{body}")

    messages = [
        {"role": "system", "content": _CITATION_JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Predicted Answer:\n{predicted_answer}\n\n"
                f"Cited Passages ({total} total):\n" + "\n\n".join(passage_blocks)
            ),
        },
    ]
    judgment, usage = fireworks.chat_json(
        messages,
        CitationJudgment,
        model=target_model,
        temperature=0.0,
    )
    supported = max(0, min(total, int(judgment.supported_citations)))
    precision = round(supported / total, 4)
    return (
        CitationJudgment(
            supported_citations=supported,
            total_citations=total,
            citation_precision=precision,
            reason=judgment.reason,
        ),
        usage,
    )
