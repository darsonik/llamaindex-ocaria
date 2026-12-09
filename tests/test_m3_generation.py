"""Unit tests for M3 calculator, grounding validator, generator, judge, and eval metrics."""

from unittest.mock import MagicMock

import pytest

from analyst.config import Settings
from analyst.generate.answer import DraftAnswer, generate_answer
from analyst.generate.calculator import CalculationSpec, evaluate_calculations, safe_eval_expr
from analyst.generate.validator import extract_numeric_tokens, numbers_match, validate_answer
from analyst.retrieve.hybrid import RetrievedChunk
from eval.judge import AnswerJudgment, CitationJudgment, judge_answer, judge_citations
from eval.metrics import aggregate_answer_metrics


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            doc_name="ADOBE_2017_10K",
            company_slug="adobe",
            doc_type="10-K",
            fiscal_year=2017,
            page_number=54,
            chunk_type="table",
            section_path="Consolidated Statements of Cash Flows",
            contextual_header="[Adobe | FY2017 | 10-K | p.54 | Cash Flows]",
            content="Purchases of property and equipment: $(178.1) million in 2017. Revenue: $7,301.5 million.",
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-1",
            doc_name="GENERALMILLS_2019_10K",
            company_slug="generalmills",
            doc_type="10-K",
            fiscal_year=2019,
            page_number=55,
            chunk_type="table",
            section_path="Balance Sheet",
            contextual_header="[General Mills | FY2019 | 10-K | p.55 | Balance Sheet]",
            content="Inventories: 1,559.3 and 1,642.2. Accounts receivable: 1,679.7 and 1,684.2.",
        ),
    ]


def test_calculator_safe_eval_chained_and_security() -> None:
    specs = [
        CalculationSpec(label="DIO", expr="365 * ((1559.3 + 1642.2) / 2) / 10500"),
        CalculationSpec(label="DSO", expr="365 * ((1679.7 + 1684.2) / 2) / 16865"),
        CalculationSpec(label="DPO", expr="95.0"),
        CalculationSpec(label="CCC", expr="round(DIO + DSO - DPO, 2)"),
    ]
    results = evaluate_calculations(specs)
    assert all(r.error is None and r.result is not None for r in results)
    expected_ccc = round(results[0].result + results[1].result - 95.0, 2)
    assert results[3].result == pytest.approx(expected_ccc)

    with pytest.raises(ValueError, match="Division by zero"):
        safe_eval_expr("10 / 0")

    with pytest.raises(ValueError, match="safety limit"):
        safe_eval_expr("2 ** 500")

    for bad_expr in (
        "__import__('os').system('echo hi')",
        "(1).__class__.__bases__",
        "[x for x in [1, 2]]",
    ):
        with pytest.raises(ValueError):
            safe_eval_expr(bad_expr)


def test_validator_unit_sign_percent_and_structural_filtering() -> None:
    chunks = _sample_chunks()

    # Structural tokens (FY2017, 10-K, Q2, Item 8, Jan 28, 2023, [c1]) are ignored
    tokens = extract_numeric_tokens(
        "In FY2017 (10-K, Q2, Item 8, ended January 28, 2023), CapEx was $178.1M [c1].",
        ignore_structural=True,
    )
    assert len(tokens) == 1
    assert tokens[0][1] == pytest.approx(178_100_000.0)

    # Unit & sign normalization: $1.2B == 1,200M; (178.1) million == $178.1M
    assert numbers_match(1.2e9, False, 1200e6, False)
    assert numbers_match(-178.1e6, False, 178.1e6, False)
    assert numbers_match(2.44, True, 0.02439, False)

    # Valid grounded answer with calculation
    calcs = evaluate_calculations([CalculationSpec(label="capex_pct", expr="178.1 / 7301.5")])
    report = validate_answer(
        "Adobe's FY2017 CapEx was $178.1M, or 2.44% of $7,301.5M revenue [c1].",
        ["c1"],
        chunks,
        calcs,
    )
    assert report.valid
    assert report.numbers_grounded == report.numbers_total

    # Invalid citation ID
    bad_cit = validate_answer("CapEx was $178.1M [c9].", ["c9"], chunks, calcs)
    assert not bad_cit.valid
    assert bad_cit.invalid_citations == ["c9"]

    # Missing citation
    no_cit = validate_answer("CapEx was $178.1M.", [], chunks, calcs)
    assert not no_cit.valid
    assert no_cit.missing_citations

    # Ungrounded answer number
    bad_num = validate_answer("CapEx was $999.0M [c1].", ["c1"], chunks, calcs)
    assert not bad_num.valid
    assert "$999.0M" in bad_num.ungrounded_numbers

    # Ungrounded calculation input
    bad_calc = evaluate_calculations([CalculationSpec(label="bad", expr="8888 / 7301.5")])
    bad_calc_report = validate_answer("Result was 121.7% [c1].", ["c1"], chunks, bad_calc)
    assert not bad_calc_report.valid
    assert bad_calc_report.ungrounded_calc_inputs == ["bad:8888"]


def test_generate_answer_retry_recovers_and_falls_back_when_exhausted() -> None:
    chunks = _sample_chunks()
    cfg = Settings(_env_file=None, fireworks_api_key="fw-test", fireworks_llm_model="qwen4-max")

    # 1) First draft writes wrong mental math (9.9%), retry fixes using Python calc output (2.44%)
    mock_fw = MagicMock()
    mock_fw.settings = cfg
    mock_fw.chat_json.side_effect = [
        (
            DraftAnswer(
                answer="CapEx was 9.9% of revenue [c1].",
                citations=["c1"],
                calculations=[CalculationSpec(label="ratio", expr="178.1 / 7301.5")],
            ),
            {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
        ),
        (
            DraftAnswer(
                answer="CapEx was 2.44% of revenue ($178.1M / $7,301.5M) [c1].",
                citations=["c1"],
                calculations=[CalculationSpec(label="ratio", expr="178.1 / 7301.5")],
            ),
            {"prompt_tokens": 150, "completion_tokens": 35, "total_tokens": 185},
        ),
    ]

    recovered = generate_answer("What was CapEx % of revenue?", chunks, mock_fw)
    assert recovered.retried is True
    assert recovered.insufficient_evidence is False
    assert recovered.grounding.valid is True
    assert recovered.citations[0].id == "c1"
    assert recovered.usage["total_tokens"] == 315

    # 2) Exhausted retry falls back to insufficient_evidence=True
    mock_fw.chat_json.side_effect = [
        (
            DraftAnswer(answer="CapEx was $999M [c1].", citations=["c1"]),
            {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        ),
        (
            DraftAnswer(answer="CapEx was $888M [c1].", citations=["c1"]),
            {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
        ),
    ]
    failed = generate_answer("What was CapEx?", chunks, mock_fw)
    assert failed.retried is True
    assert failed.insufficient_evidence is True
    assert failed.citations == []

    # 3) use_validator=False bypasses retry
    mock_fw.chat_json.side_effect = [
        (
            DraftAnswer(answer="CapEx was $999M [c1].", citations=["c1"]),
            {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        ),
    ]
    unvalidated = generate_answer(
        "What was CapEx?",
        chunks,
        mock_fw,
        use_calculator=False,
        use_validator=False,
    )
    assert unvalidated.retried is False
    assert unvalidated.insufficient_evidence is False
    assert unvalidated.answer == "CapEx was $999M [c1]."


def test_judge_uses_judge_model_and_handles_refusals_and_citations() -> None:
    chunks = _sample_chunks()
    cfg = Settings(
        _env_file=None,
        fireworks_api_key="fw-test",
        fireworks_llm_model="accounts/fireworks/models/qwen4-max",
        fireworks_judge_model="accounts/fireworks/models/glm-5p3",
    )
    mock_fw = MagicMock()
    mock_fw.settings = cfg

    # Refusal short-circuits without calling LLM
    refused, usage = judge_answer(
        "Q?",
        "$178M",
        None,
        "Insufficient evidence.",
        insufficient_evidence=True,
        fireworks=mock_fw,
    )
    assert refused.label == "refused"
    assert usage["total_tokens"] == 0
    mock_fw.chat_json.assert_not_called()

    # Non-refusal calls judge model (NOT generator model)
    mock_fw.chat_json.return_value = (
        AnswerJudgment(label="correct", reason="Matches within 1%"),
        {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95},
    )
    graded, _ = judge_answer(
        "What was CapEx?",
        "$178.1M",
        None,
        "Adobe CapEx was $178.1M [c1].",
        insufficient_evidence=False,
        fireworks=mock_fw,
    )
    assert graded.label == "correct"
    assert mock_fw.chat_json.call_args.kwargs["model"] == "accounts/fireworks/models/glm-5p3"

    # Citation judge clamps and computes precision
    mock_fw.chat_json.return_value = (
        CitationJudgment(
            supported_citations=1,
            total_citations=1,
            citation_precision=1.0,
            reason="Supported",
        ),
        {"prompt_tokens": 90, "completion_tokens": 15, "total_tokens": 105},
    )
    from analyst.generate.answer import CitedChunk

    cited = [
        CitedChunk(
            id="c1",
            chunk_id="chunk-1",
            document_id="doc-1",
            doc_name="ADOBE_2017_10K",
            page_number=54,
        )
    ]
    cit_res, _ = judge_citations(
        "CapEx was $178.1M [c1].",
        cited,
        {"chunk-1": chunks[0]},
        fireworks=mock_fw,
    )
    assert cit_res.citation_precision == 1.0


def test_aggregate_answer_metrics_overall_and_by_type() -> None:
    rows = [
        {
            "question_type": "metrics-generated",
            "judge_label": "correct",
            "citation_precision": 1.0,
            "grounding_rate": 1.0,
            "cost_usd": 0.002,
            "latency_ms": 4000.0,
            "doc_resolved_includes_gold": True,
            "doc_resolved_narrow": True,
            "recall_at_1": 1.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "recall_at_8": 1.0,
            "hit_at_5": 1.0,
            "mrr": 1.0,
        },
        {
            "question_type": "novel-generated",
            "judge_label": "refused",
            "citation_precision": 0.0,
            "grounding_rate": 1.0,
            "cost_usd": 0.001,
            "latency_ms": 2000.0,
            "doc_resolved_includes_gold": True,
            "doc_resolved_narrow": False,
            "recall_at_1": 0.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "recall_at_8": 1.0,
            "hit_at_5": 1.0,
            "mrr": 0.5,
        },
    ]
    summary = aggregate_answer_metrics(rows)
    assert summary["question_count"] == 2
    assert summary["answer_accuracy"] == pytest.approx(0.5)
    assert summary["refusal_rate"] == pytest.approx(0.5)
    assert summary["citation_precision"] == pytest.approx(0.5)
    assert summary["total_cost_usd"] == pytest.approx(0.003)
    assert set(summary["by_question_type"].keys()) == {"metrics-generated", "novel-generated"}
