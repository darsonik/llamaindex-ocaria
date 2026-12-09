"""Cited answer generation, safe arithmetic calculation, and grounding validation."""

from analyst.generate.answer import (
    CitedChunk,
    DraftAnswer,
    GeneratedAnswer,
    estimate_cost_usd,
    format_context_blocks,
    generate_answer,
)
from analyst.generate.calculator import (
    CalculationResult,
    CalculationSpec,
    evaluate_calculations,
    safe_eval_expr,
)
from analyst.generate.validator import (
    GroundingReport,
    extract_citation_ids,
    extract_numeric_tokens,
    numbers_match,
    validate_answer,
)

__all__ = [
    "CalculationResult",
    "CalculationSpec",
    "CitedChunk",
    "DraftAnswer",
    "GeneratedAnswer",
    "GroundingReport",
    "estimate_cost_usd",
    "evaluate_calculations",
    "extract_citation_ids",
    "extract_numeric_tokens",
    "format_context_blocks",
    "generate_answer",
    "numbers_match",
    "safe_eval_expr",
    "validate_answer",
]
