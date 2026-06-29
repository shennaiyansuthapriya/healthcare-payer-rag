"""
Payer policy document CRUD + upload + indexing endpoints.
"""
import math
import uuid
from typing import Optional

from fastapi import (
    APIRouter, BackgroundTasks, Depends, File, Form,
    HTTPException, Query, UploadFile, status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_async_session
from app.models.policy import DocumentType, PayerType, PolicyCategory, PolicyStatus
from app.schemas.policy import (
    PolicyDocumentCreate,
    PolicyDocumentDetailResponse,
    PolicyDocumentResponse,
    PolicyDocumentUpdate,
    PaginatedPolicies,
)
from app.services import policy_service

router = APIRouter(prefix="/policies", tags=["policies"])


@router.post("/upload", response_model=PolicyDocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_policy(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    payer_name: str = Form(...),
    title: str = Form(...),
    payer_type: PayerType = Form(PayerType.COMMERCIAL),
    document_type: DocumentType = Form(DocumentType.OTHER),
    category: PolicyCategory = Form(PolicyCategory.OTHER),
    policy_number: Optional[str] = Form(None),
    version: Optional[str] = Form(None),
    effective_date: Optional[str] = Form(None),
    expiry_date: Optional[str] = Form(None),
    auto_index: bool = Form(True),
    db: AsyncSession = Depends(get_async_session),
):
    """
    Upload a payer policy PDF or DOCX.
    If auto_index=True, Qdrant indexing runs in background.
    """
    from datetime import date

    def parse_date(s: Optional[str]) -> Optional[date]:
        return date.fromisoformat(s) if s else None

    meta = PolicyDocumentCreate(
        payer_name=payer_name,
        payer_type=payer_type,
        title=title,
        document_type=document_type,
        category=category,
        policy_number=policy_number,
        version=version,
        effective_date=parse_date(effective_date),
        expiry_date=parse_date(expiry_date),
    )

    try:
        doc = await policy_service.upload_and_create_policy(db, file, meta)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if auto_index:
        background_tasks.add_task(_background_index, str(doc.id), doc.file_path)

    return doc


async def _background_index(doc_id: str, file_path: str) -> None:
    from app.db.session import async_session_ctx
    async with async_session_ctx() as db:
        await policy_service.trigger_indexing(db, uuid.UUID(doc_id))


@router.get("", response_model=PaginatedPolicies)
async def list_policies(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    payer_name: Optional[str] = None,
    payer_type: Optional[PayerType] = None,
    category: Optional[PolicyCategory] = None,
    status: Optional[PolicyStatus] = None,
    is_indexed: Optional[bool] = None,
    db: AsyncSession = Depends(get_async_session),
):
    items, total = await policy_service.list_policies(
        db, page, page_size, payer_name, payer_type, category, status, is_indexed
    )
    return PaginatedPolicies(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        pages=math.ceil(total / page_size) if total else 0,
    )


@router.get("/{doc_id}", response_model=PolicyDocumentDetailResponse)
async def get_policy(
    doc_id: uuid.UUID,
    db: AsyncSession = Depends(get_async_session),
):
    doc = await policy_service.get_policy(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Policy document not found")
    return doc


@router.patch("/{doc_id}", response_model=PolicyDocumentResponse)
async def update_policy(
    doc_id: uuid.UUID,
    payload: PolicyDocumentUpdate,
    db: AsyncSession = Depends(get_async_session),
):
    doc = await policy_service.update_policy(db, doc_id, payload)
    if not doc:
        raise HTTPException(status_code=404, detail="Policy document not found")
    return doc


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_policy(
    doc_id: uuid.UUID,
    db: AsyncSession = Depends(get_async_session),
):
    deleted = await policy_service.delete_policy(db, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Policy document not found")


@router.post("/{doc_id}/index", response_model=dict)
async def index_policy(
    doc_id: uuid.UUID,
    db: AsyncSession = Depends(get_async_session),
):
    """Trigger (or re-trigger) indexing for a policy document."""
    try:
        stats = await policy_service.trigger_indexing(db, doc_id)
        return {"status": "indexed", **stats}
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
