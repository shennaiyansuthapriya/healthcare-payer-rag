"""
Policy document business logic — upload, CRUD, index.
"""
import logging
import uuid
from pathlib import Path
from typing import Optional

from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.ingestion.indexer import index_policy_document, reindex_policy_document
from app.models.policy import DocumentType, PayerType, PolicyCategory, PolicyDocument, PolicyStatus
from app.schemas.policy import PolicyDocumentCreate, PolicyDocumentUpdate

settings = get_settings()
logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("./policy_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB


async def upload_and_create_policy(
    db: AsyncSession,
    file: UploadFile,
    meta: PolicyDocumentCreate,
) -> PolicyDocument:
    if file.content_type not in ALLOWED_TYPES:
        raise ValueError(f"File type {file.content_type!r} not allowed. Upload PDF or DOCX.")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds 100 MB limit ({len(content):,} bytes)")

    dest = UPLOAD_DIR / f"{uuid.uuid4()}_{file.filename}"
    dest.write_bytes(content)

    doc = PolicyDocument(
        id=uuid.uuid4(),
        payer_name=meta.payer_name,
        payer_type=meta.payer_type,
        payer_id=meta.payer_id,
        title=meta.title,
        document_type=meta.document_type,
        category=meta.category,
        policy_number=meta.policy_number,
        version=meta.version,
        effective_date=meta.effective_date,
        expiry_date=meta.expiry_date,
        icd_codes=meta.icd_codes,
        cpt_codes=meta.cpt_codes,
        hcpcs_codes=meta.hcpcs_codes,
        file_path=str(dest),
        file_name=file.filename,
        file_size_bytes=len(content),
        status=PolicyStatus.ACTIVE,
        is_indexed=False,
    )
    db.add(doc)
    await db.flush()
    return doc


async def get_policy(db: AsyncSession, doc_id: uuid.UUID) -> Optional[PolicyDocument]:
    result = await db.execute(
        select(PolicyDocument)
        .where(PolicyDocument.id == doc_id)
        .options(selectinload(PolicyDocument.sections))
    )
    return result.scalar_one_or_none()


async def list_policies(
    db: AsyncSession,
    page: int = 1,
    page_size: int = 20,
    payer_name: Optional[str] = None,
    payer_type: Optional[PayerType] = None,
    category: Optional[PolicyCategory] = None,
    status: Optional[PolicyStatus] = None,
    is_indexed: Optional[bool] = None,
) -> tuple[list[PolicyDocument], int]:
    query = select(PolicyDocument)

    if payer_name:
        query = query.where(PolicyDocument.payer_name.ilike(f"%{payer_name}%"))
    if payer_type:
        query = query.where(PolicyDocument.payer_type == payer_type)
    if category:
        query = query.where(PolicyDocument.category == category)
    if status:
        query = query.where(PolicyDocument.status == status)
    if is_indexed is not None:
        query = query.where(PolicyDocument.is_indexed == is_indexed)

    count_result = await db.execute(select(func.count()).select_from(query.subquery()))
    total = count_result.scalar_one()

    offset = (page - 1) * page_size
    query = query.order_by(PolicyDocument.created_at.desc()).offset(offset).limit(page_size)
    result = await db.execute(query)
    return result.scalars().all(), total


async def update_policy(
    db: AsyncSession,
    doc_id: uuid.UUID,
    payload: PolicyDocumentUpdate,
) -> Optional[PolicyDocument]:
    doc = await get_policy(db, doc_id)
    if not doc:
        return None
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(doc, field, value)
    await db.flush()
    return doc


async def delete_policy(db: AsyncSession, doc_id: uuid.UUID) -> bool:
    doc = await get_policy(db, doc_id)
    if not doc:
        return False

    from app.core.vectorstore import delete_policy_vectors
    delete_policy_vectors(str(doc_id))

    if doc.file_path and Path(doc.file_path).exists():
        Path(doc.file_path).unlink(missing_ok=True)

    await db.delete(doc)
    await db.flush()
    return True


async def trigger_indexing(db: AsyncSession, doc_id: uuid.UUID) -> dict:
    doc = await get_policy(db, doc_id)
    if not doc:
        raise ValueError(f"PolicyDocument {doc_id} not found")
    if not doc.file_path or not Path(doc.file_path).exists():
        raise FileNotFoundError(f"File not found: {doc.file_path}")

    if doc.is_indexed:
        return await reindex_policy_document(db, doc_id, doc.file_path)
    return await index_policy_document(db, doc_id, doc.file_path)
