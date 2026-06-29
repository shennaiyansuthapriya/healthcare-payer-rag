"""
LlamaIndex-based RAG query pipeline for healthcare payer policies.
Mirrors Ensemble Health Partners' query engine architecture.

Pipeline:
  1. Qdrant dense retrieval (top-K)
  2. Cohere Rerank (cross-encoder)
  3. LlamaIndex ResponseSynthesizer (GPT-4o)
"""
import logging
import time
from typing import Any, Optional

from llama_index.core import Settings as LlamaSettings
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.llms.openai import OpenAI

from app.config import get_settings
from app.core.retriever import HealthcareRetriever, RankedResult
from app.rag.prompts import (
    DENIAL_ANALYSIS_SYSTEM,
    DENIAL_ANALYSIS_USER,
    POLICY_QA_SYSTEM,
    POLICY_QA_USER,
    POLICY_SUMMARY_SYSTEM,
    PRIOR_AUTH_SYSTEM,
    PRIOR_AUTH_USER,
)

settings = get_settings()
logger = logging.getLogger(__name__)


def _configure_llama_settings() -> None:
    """Configure LlamaIndex global settings (model, embedding)."""
    from llama_index.embeddings.openai import OpenAIEmbedding

    LlamaSettings.llm = OpenAI(
        model=settings.openai_model,
        temperature=settings.openai_temperature,
        api_key=settings.openai_api_key,
        max_tokens=2048,
    )
    LlamaSettings.embed_model = OpenAIEmbedding(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )
    LlamaSettings.chunk_size = settings.chunk_size
    LlamaSettings.chunk_overlap = settings.chunk_overlap


class HealthcareRAGPipeline:
    """
    End-to-end RAG pipeline for healthcare payer policy Q&A.

    Uses LlamaIndex for orchestration:
    - Custom retriever backed by Qdrant + Cohere Rerank
    - GPT-4o as synthesis LLM via ResponseSynthesizer
    - Citation-aware context formatting
    """

    def __init__(self):
        _configure_llama_settings()
        self.retriever = HealthcareRetriever()
        self.llm = OpenAI(
            model=settings.openai_model,
            temperature=settings.openai_temperature,
            api_key=settings.openai_api_key,
            max_tokens=2048,
        )

    def query(
        self,
        question: str,
        payer_name: Optional[str] = None,
        cpt_code: Optional[str] = None,
        category: Optional[str] = None,
        query_type: str = "policy_qa",
    ) -> dict[str, Any]:
        """
        Execute healthcare policy Q&A.

        Args:
            question: Natural language question
            payer_name: Filter by payer (e.g., "Aetna")
            cpt_code: Filter by CPT code (e.g., "72148" for MRI lumbar)
            category: Filter by policy category
            query_type: "policy_qa" | "prior_auth" | "denial_analysis"

        Returns:
            dict with answer, citations, retrieved_nodes, reranked_nodes, latency_ms
        """
        t0 = time.perf_counter()

        # Step 1: Retrieve + Rerank
        ranked_results = self.retriever.retrieve(
            query=question,
            payer_name=payer_name,
            cpt_code=cpt_code,
            category=category,
        )

        if not ranked_results:
            return {
                "answer": (
                    "No relevant payer policies found for your query. "
                    "Verify the payer name, CPT code, and ensure the policy is indexed."
                ),
                "citations": [],
                "retrieved_nodes": [],
                "reranked_nodes": [],
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "question": question,
                "query_type": query_type,
            }

        # Step 2: Format context
        context, citations = self._format_context(ranked_results)

        # Step 3: GPT-4o synthesis
        answer = self._synthesize(question, context, query_type, payer_name, cpt_code)

        latency_ms = int((time.perf_counter() - t0) * 1000)

        return {
            "answer": answer,
            "citations": citations,
            "retrieved_nodes": [
                {
                    "text": r.text[:300] + "..." if len(r.text) > 300 else r.text,
                    "payload": r.payload,
                    "qdrant_score": round(r.qdrant_score, 4),
                }
                for r in ranked_results
            ],
            "reranked_nodes": [
                {
                    "text": r.text[:300] + "..." if len(r.text) > 300 else r.text,
                    "payer_name": r.payload.get("payer_name", ""),
                    "section_type": r.payload.get("section_type", ""),
                    "cohere_relevance_score": round(r.cohere_relevance_score, 4),
                    "rank": r.rank,
                }
                for r in ranked_results
            ],
            "latency_ms": latency_ms,
            "question": question,
            "query_type": query_type,
        }

    def check_prior_auth(
        self,
        payer_name: str,
        procedure_name: str,
        cpt_code: str,
        icd_codes: list[str],
    ) -> dict[str, Any]:
        """Determine prior authorization requirements for a procedure."""
        query = f"Prior authorization requirements for {procedure_name} ({cpt_code}) for {', '.join(icd_codes)} diagnosis"
        ranked = self.retriever.retrieve(query=query, payer_name=payer_name, cpt_code=cpt_code)
        context, citations = self._format_context(ranked)

        prompt = PRIOR_AUTH_USER.format(
            payer_name=payer_name,
            procedure_name=procedure_name,
            cpt_code=cpt_code,
            icd_codes=", ".join(icd_codes),
            context=context,
        )
        system = PRIOR_AUTH_SYSTEM
        answer = self.llm.complete(f"{system}\n\n{prompt}").text

        return {
            "payer_name": payer_name,
            "procedure_name": procedure_name,
            "cpt_code": cpt_code,
            "icd_codes": icd_codes,
            "authorization_analysis": answer,
            "citations": citations,
        }

    def summarise_policy(self, policy_text: str, payer_name: str, policy_title: str) -> str:
        prompt = (
            f"{POLICY_SUMMARY_SYSTEM}\n\n"
            f"Payer: {payer_name}\nPolicy: {policy_title}\n\n"
            f"Full Text:\n{policy_text[:8000]}\n\nSummary:"
        )
        return self.llm.complete(prompt).text

    def _format_context(self, results: list[RankedResult]) -> tuple[str, list[dict]]:
        context_parts: list[str] = []
        citations: list[dict] = []
        seen_payers: set[str] = set()

        for r in results:
            p = r.payload
            payer = p.get("payer_name", "Unknown Payer")
            policy_num = p.get("policy_number", "")
            section_title = p.get("section_title", "")
            section_type = p.get("section_type", "")
            cpt_codes = p.get("cpt_codes", [])

            cite_label = f"[{payer}"
            if policy_num:
                cite_label += f", Policy {policy_num}"
            if section_title:
                cite_label += f", {section_title}"
            if section_type:
                cite_label += f" ({section_type})"
            cite_label += "]"

            context_parts.append(f"{cite_label}\n{r.text}\n")

            citation = {
                "payer_name": payer,
                "policy_number": policy_num,
                "section_title": section_title,
                "section_type": section_type,
                "cpt_codes": cpt_codes if isinstance(cpt_codes, list) else [],
                "cohere_relevance_score": round(r.cohere_relevance_score, 4),
                "rank": r.rank,
            }
            if payer not in seen_payers:
                citations.append(citation)
                seen_payers.add(payer)

        return "\n---\n".join(context_parts), citations

    def _synthesize(
        self,
        question: str,
        context: str,
        query_type: str,
        payer_name: Optional[str],
        cpt_code: Optional[str],
    ) -> str:
        system = POLICY_QA_SYSTEM
        user = POLICY_QA_USER.format(context=context, question=question)
        prompt = f"{system}\n\n{user}"
        return self.llm.complete(prompt).text


_pipeline: Optional[HealthcareRAGPipeline] = None


def get_rag_pipeline() -> HealthcareRAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = HealthcareRAGPipeline()
    return _pipeline
