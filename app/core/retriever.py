"""
Healthcare RAG retriever: Qdrant dense search → Cohere Rerank.
Mirrors Ensemble Health Partners' two-stage retrieval pipeline.

Stage 1: Qdrant HNSW approximate nearest-neighbor search (top-K candidates)
Stage 2: Cohere Rerank v3 — cross-encoder reranking for medical precision
"""
import logging
from dataclasses import dataclass
from typing import Optional

import cohere
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.core.vectorstore import search_policies

settings = get_settings()
logger = logging.getLogger(__name__)


@dataclass
class RankedResult:
    text: str
    payload: dict
    qdrant_score: float
    cohere_relevance_score: float
    rank: int


class HealthcareRetriever:
    """
    Two-stage retriever for healthcare payer policy documents.

    Stage 1: Qdrant dense vector search (text-embedding-3-large)
    Stage 2: Cohere Rerank v3 cross-encoder for medical precision

    The cross-encoder is critical for healthcare because:
    - ICD codes in queries need exact match awareness
    - CPT procedure specificity matters (e.g., 93000 vs 93010 ECG)
    - "covered" vs "not covered" polarity must be correctly ranked
    """

    def __init__(self):
        self._cohere_client: Optional[cohere.Client] = None

    @property
    def cohere_client(self) -> cohere.Client:
        if self._cohere_client is None:
            self._cohere_client = cohere.Client(api_key=settings.cohere_api_key)
        return self._cohere_client

    def retrieve(
        self,
        query: str,
        payer_name: Optional[str] = None,
        cpt_code: Optional[str] = None,
        category: Optional[str] = None,
        collection: str = None,
    ) -> list[RankedResult]:
        """
        Retrieve and rerank policy documents for a query.

        Args:
            query: Natural language query (e.g., "Is MRI covered for low back pain under Aetna?")
            payer_name: Optional payer filter (e.g., "Aetna")
            cpt_code: Optional CPT code filter (e.g., "72148")
            category: Optional category filter
            collection: Qdrant collection to search

        Returns:
            Reranked list of policy chunks
        """
        # ── Stage 1: Qdrant vector search ─────────────────────────────────────
        candidates = search_policies(
            query_text=query,
            collection=collection,
            top_k=settings.retrieval_top_k,
            payer_name=payer_name,
            cpt_code=cpt_code,
            category=category,
        )

        if not candidates:
            logger.warning("No candidates from Qdrant for query: %r", query[:80])
            return []

        # ── Stage 2: Cohere Rerank ─────────────────────────────────────────────
        return self._cohere_rerank(query, candidates)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def _cohere_rerank(self, query: str, candidates: list[dict]) -> list[RankedResult]:
        """Rerank candidates using Cohere cross-encoder."""
        if not settings.cohere_api_key:
            logger.warning("Cohere API key not set — skipping rerank, returning by Qdrant score")
            return [
                RankedResult(
                    text=c["text"],
                    payload=c["payload"],
                    qdrant_score=c["score"],
                    cohere_relevance_score=c["score"],
                    rank=i,
                )
                for i, c in enumerate(candidates)
            ]

        documents = [c["text"] for c in candidates]
        response = self.cohere_client.rerank(
            query=query,
            documents=documents,
            model=settings.cohere_rerank_model,
            top_n=settings.cohere_rerank_top_n,
        )

        results: list[RankedResult] = []
        for i, rerank_result in enumerate(response.results):
            original = candidates[rerank_result.index]
            results.append(
                RankedResult(
                    text=original["text"],
                    payload=original["payload"],
                    qdrant_score=original["score"],
                    cohere_relevance_score=rerank_result.relevance_score,
                    rank=i,
                )
            )

        logger.info(
            "Cohere rerank: %d candidates → top %d results for query %r",
            len(candidates),
            len(results),
            query[:60],
        )
        return results
