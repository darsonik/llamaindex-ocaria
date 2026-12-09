"""Unit tests for M0 setup, config, Fireworks provider, FinanceBench registry, and estimator."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from analyst.config import Settings
from analyst.ingest.estimate import calculate_tier_costs, select_pilot_documents
from analyst.ingest.financebench import FinanceBenchEvidence, parse_doc_name
from analyst.providers.fireworks import QUERY_EMBED_INSTRUCTION, FireworksClient


def test_settings_strips_inline_comments_and_validates_dimensions() -> None:
    cfg = Settings(
        _env_file=None,
        fireworks_judge_model="accounts/fireworks/models/glm-5p3  # eval harness only",
        fireworks_llm_model="  accounts/fireworks/models/qwen4-max  ",
    )
    assert cfg.fireworks_judge_model == "accounts/fireworks/models/glm-5p3"
    assert cfg.fireworks_llm_model == "accounts/fireworks/models/qwen4-max"
    assert cfg.embed_dimensions == 1024

    with pytest.raises(ValidationError):
        Settings(_env_file=None, embed_dimensions=4096)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, embed_dimensions=0)


def test_fireworks_client_enforces_dimensions_and_asymmetric_query_prefix() -> None:
    mock_openai = MagicMock()
    mock_openai.embeddings.create.side_effect = [
        SimpleNamespace(
            data=[
                SimpleNamespace(index=0, embedding=[0.1] * 1024),
                SimpleNamespace(index=1, embedding=[0.2] * 1024),
            ]
        ),
        SimpleNamespace(
            data=[
                SimpleNamespace(index=0, embedding=[0.3] * 1024),
            ]
        ),
    ]

    cfg = Settings(
        _env_file=None,
        fireworks_api_key="fw-test",
        fireworks_embed_model="accounts/fireworks/models/qwen3-embedding-8b",
    )
    client = FireworksClient(settings=cfg, openai_client=mock_openai)

    doc_vecs = client.embed_documents(["chunk one", "chunk two"], batch_size=10)
    assert len(doc_vecs) == 2
    assert all(len(v) == 1024 for v in doc_vecs)

    first_call = mock_openai.embeddings.create.call_args_list[0].kwargs
    assert first_call["dimensions"] == 1024
    assert first_call["input"] == ["chunk one", "chunk two"]

    q_vec = client.embed_query("What was Adobe FY2017 capex?")
    assert len(q_vec) == 1024

    second_call = mock_openai.embeddings.create.call_args_list[1].kwargs
    assert second_call["dimensions"] == 1024
    assert second_call["input"] == [f"{QUERY_EMBED_INSTRUCTION}What was Adobe FY2017 capex?"]


def test_fireworks_client_rejects_mismatched_vector_dimensions() -> None:
    mock_openai = MagicMock()
    mock_openai.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=[0.1] * 4096)]
    )
    cfg = Settings(_env_file=None, fireworks_api_key="fw-test")
    client = FireworksClient(settings=cfg, openai_client=mock_openai)

    with pytest.raises(ValueError, match="Expected 1024-dim embedding, got 4096"):
        client.embed_documents(["bad vector"])


@pytest.mark.parametrize(
    ("doc_name", "expected_slug", "expected_type", "expected_year", "expected_quarter"),
    [
        ("ADOBE_2017_10K", "adobe", "10-K", 2017, None),
        ("3M_2023Q2_10Q", "3m", "10-Q", 2023, 2),
        ("FOOTLOCKER_2022_8K_dated_2022-08-19", "footlocker", "8-K", 2022, None),
        ("AMCOR_2022_8K_dated-2022-07-01", "amcor", "8-K", 2022, None),
        ("JOHNSON_JOHNSON_2022Q4_EARNINGS", "johnson-johnson", "EARNINGS", 2022, 4),
        ("Pfizer_2023Q2_10Q", "pfizer", "10-Q", 2023, 2),
    ],
)
def test_parse_doc_name_variants(
    doc_name: str,
    expected_slug: str,
    expected_type: str,
    expected_year: int,
    expected_quarter: int | None,
) -> None:
    parsed = parse_doc_name(doc_name)
    assert parsed["company_slug"] == expected_slug
    assert parsed["doc_type"] == expected_type
    assert parsed["fiscal_year"] == expected_year
    assert parsed["fiscal_quarter"] == expected_quarter


def test_evidence_page_number_is_converted_to_1_based() -> None:
    ev0 = FinanceBenchEvidence(doc_name="ADOBE_2017_10K", evidence_page_num=0)
    ev53 = FinanceBenchEvidence(evidence_doc_name="ADOBE_2017_10K", evidence_page_num=53)
    assert ev0.page_number_1based == 1
    assert ev53.page_number_1based == 54


def test_calculate_tier_costs_and_pilot_selection() -> None:
    costs = calculate_tier_costs(1_000)
    assert costs["fast"]["total_credits"] == 1_000
    assert costs["fast"]["fits_in_free_tier"] is True
    assert costs["cost_effective"]["total_credits"] == 3_000
    assert costs["agentic"]["total_credits"] == 10_000
    assert costs["agentic_plus"]["total_credits"] == 45_000
    assert costs["agentic_plus"]["fits_in_free_tier"] is False
    assert costs["agentic_plus"]["net_after_free_usd_at_1_50"] == 52.50

    sample_records = [
        {"doc_name": "A_10K", "doc_type": "10-K", "page_count": 120},
        {"doc_name": "B_10K", "doc_type": "10-K", "page_count": 200},
        {"doc_name": "C_10K", "doc_type": "10-K", "page_count": 320},
        {"doc_name": "D_10Q", "doc_type": "10-Q", "page_count": 65},
        {"doc_name": "E_8K", "doc_type": "8-K", "page_count": 18},
        {"doc_name": "F_EARNINGS", "doc_type": "EARNINGS", "page_count": 12},
    ]
    pilot = select_pilot_documents(sample_records, count=5)
    assert len(pilot) == 5
    pilot_types = {d["doc_type"] for d in pilot}
    assert {"EARNINGS", "8-K", "10-Q", "10-K"}.issubset(pilot_types)
