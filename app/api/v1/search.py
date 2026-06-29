"""
Healthcare policy search and prior authorization endpoints.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_async_session
from app.schemas.search import PolicySearchRequest, PolicySearchResponse, PriorAuthRequest, PriorAuthResponse
from app.services.search_service import policy_search, prior_auth_check

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=PolicySearchResponse)
async def search_policies(
    request: PolicySearchRequest,
    db: AsyncSession = Depends(get_async_session),
):
    """
    Natural language search over indexed payer policies.

    Examples:
    - "Is lumbar MRI (CPT 72148) covered for Aetna commercial members with L4-L5 disc herniation?"
    - "What are Cigna's prior auth requirements for hip replacement?"
    - "Does United Healthcare cover continuous glucose monitoring for Type 2 diabetes?"
    """
    try:
        return await policy_search(db, request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")


@router.post("/prior-auth", response_model=PriorAuthResponse)
async def check_prior_authorization(
    request: PriorAuthRequest,
    db: AsyncSession = Depends(get_async_session),
):
    """
    Check prior authorization requirements for a specific procedure.
    Identifies criteria, documentation needs, and typical timelines.
    """
    try:
        return await prior_auth_check(db, request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prior auth check failed: {exc}")
