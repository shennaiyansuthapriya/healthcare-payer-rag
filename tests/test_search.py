"""Tests for healthcare policy search endpoints. Qdrant/Cohere/OpenAI mocked."""
from unittest.mock import MagicMock, patch

import pytest
from httpx import AsyncClient

MOCK_SEARCH_RESULT = {
    "question": "Is lumbar MRI covered for Aetna members with disc herniation?",
    "answer": (
        "Yes, lumbar MRI (CPT 72148) is covered for Aetna commercial members with "
        "documented disc herniation (ICD-10 M51.16) when conservative therapy has failed "
        "for 6 weeks. [Aetna, Policy CPB-0148, Section 3 - Coverage Criteria]"
    ),
    "query_type": "policy_qa",
    "citations": [
        {
            "payer_name": "Aetna",
            "policy_number": "CPB-0148",
            "section_title": "Coverage Criteria",
            "section_type": "coverage_criteria",
            "cpt_codes": ["72148"],
            "cohere_relevance_score": 0.96,
            "rank": 0,
        }
    ],
    "retrieved_nodes": [
        {
            "text": "Lumbar MRI is covered when...",
            "payload": {"payer_name": "Aetna", "cpt_codes": ["72148"]},
            "qdrant_score": 0.88,
        }
    ],
    "reranked_nodes": [
        {
            "text": "Lumbar MRI is covered when...",
            "payer_name": "Aetna",
            "section_type": "coverage_criteria",
            "cohere_relevance_score": 0.96,
            "rank": 0,
        }
    ],
    "latency_ms": 845,
}


@pytest.mark.asyncio
async def test_search_returns_answer(client: AsyncClient):
    with patch("app.rag.pipeline.HealthcareRAGPipeline.query", return_value=MOCK_SEARCH_RESULT):
        resp = await client.post(
            "/api/v1/search",
            json={
                "question": "Is lumbar MRI covered for Aetna members with disc herniation?",
                "payer_name": "Aetna",
                "cpt_code": "72148",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert "answer" in body
    assert "citations" in body
    assert body["latency_ms"] > 0
    assert len(body["citations"]) > 0
    assert body["citations"][0]["payer_name"] == "Aetna"


@pytest.mark.asyncio
async def test_search_short_question_rejected(client: AsyncClient):
    resp = await client.post("/api/v1/search", json={"question": "MRI"})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_search_invalid_query_type(client: AsyncClient):
    resp = await client.post(
        "/api/v1/search",
        json={"question": "What is covered?", "query_type": "invalid_type"},
    )
    assert resp.status_code == 422
