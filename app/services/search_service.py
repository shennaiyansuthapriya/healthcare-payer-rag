"""
Search service — orchestrates healthcare RAG query + audit logging.
"""
import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.policy import SearchAuditLog
from app.rag.pipeline import get_rag_pipeline
from app.schemas.search import PolicySearchRequest, PolicySearchResponse, PriorAuthRequest, PriorAuthResponse

logger = logging.getLogger(__name__)


async def policy_search(
    db: AsyncSession,
    request: PolicySearchRequest,
) -> PolicySearchResponse:
    """Execute RAG query against indexed payer policies."""
    pipeline = get_rag_pipeline()

    result = pipeline.query(
        question=request.question,
        payer_name=request.payer_name,
        cpt_code=request.cpt_code,
        category=request.category.value if request.category else None,
        query_type=request.query_type,
    )

    # Audit log
    try:
        log = SearchAuditLog(
            id=uuid.uuid4(),
            query_text=request.question,
            answer_text=result["answer"][:2000],
            retrieved_nodes=result["retrieved_nodes"],
            reranked_nodes=result["reranked_nodes"],
            latency_ms=result["latency_ms"],
            user_email=request.user_email,
            payer_filter=request.payer_name,
            cpt_filter=request.cpt_code,
        )
        db.add(log)
        await db.flush()
    except Exception as exc:
        logger.warning("Failed to write search audit log: %s", exc)

    return PolicySearchResponse(
        question=result["question"],
        answer=result["answer"],
        query_type=result["query_type"],
        citations=result["citations"],
        retrieved_nodes=result["retrieved_nodes"],
        reranked_nodes=result["reranked_nodes"],
        latency_ms=result["latency_ms"],
    )


async def prior_auth_check(
    db: AsyncSession,
    request: PriorAuthRequest,
) -> PriorAuthResponse:
    """Check prior authorization requirements for a procedure."""
    pipeline = get_rag_pipeline()

    result = pipeline.check_prior_auth(
        payer_name=request.payer_name,
        procedure_name=request.procedure_name,
        cpt_code=request.cpt_code,
        icd_codes=request.icd_codes,
    )

    return PriorAuthResponse(
        payer_name=result["payer_name"],
        procedure_name=result["procedure_name"],
        cpt_code=result["cpt_code"],
        icd_codes=result["icd_codes"],
        authorization_analysis=result["authorization_analysis"],
        citations=result["citations"],
    )
