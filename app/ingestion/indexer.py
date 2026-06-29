"""
Full policy document indexing pipeline.
Orchestrates: extract → chunk → embed → upsert (Qdrant + Postgres).
"""
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.vectorstore import delete_policy_vectors, upsert_policy_chunks
from app.ingestion.chunker import chunk_policy_document, chunk_policy_section
from app.ingestion.pdf_extractor import HealthcarePDFExtractor
from app.models.policy import PolicyDocument, PolicySection

logger = logging.getLogger(__name__)
_extractor = HealthcarePDFExtractor()


async def index_policy_document(
    db: AsyncSession,
    doc_id: uuid.UUID,
    file_path: str,
) -> dict:
    """
    Full indexing pipeline for a payer policy document.

    1. Extract text + sections from PDF
    2. Store raw_text + summary in Postgres
    3. Chunk full text → embed → upsert to Qdrant policies collection
    4. Chunk each section → embed → upsert to Qdrant criteria collection
    5. Persist PolicySection records to Postgres
    6. Mark document.is_indexed = True
    """
    from sqlalchemy import select

    result = await db.execute(select(PolicyDocument).where(PolicyDocument.id == doc_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise ValueError(f"PolicyDocument {doc_id} not found")

    stats = {
        "doc_id": str(doc_id),
        "title": doc.title,
        "pages_extracted": 0,
        "sections_found": 0,
        "policy_chunks": 0,
        "section_chunks": 0,
        "errors": [],
    }

    try:
        # ── Step 1: Extract ────────────────────────────────────────────────
        extracted = _extractor.extract(file_path)
        stats["pages_extracted"] = len(extracted.pages)
        full_text = "\n\n".join(p["text"] for p in extracted.pages)
        doc.raw_text = full_text
        doc.page_count = len(extracted.pages)

        # Update medical codes
        if extracted.all_icd_codes:
            doc.icd_codes = extracted.all_icd_codes
        if extracted.all_cpt_codes:
            doc.cpt_codes = extracted.all_cpt_codes
        if extracted.all_hcpcs_codes:
            doc.hcpcs_codes = extracted.all_hcpcs_codes

        # ── Step 2: Generate summary ───────────────────────────────────────
        if len(full_text) > 200:
            try:
                from app.rag.pipeline import get_rag_pipeline
                pipeline = get_rag_pipeline()
                doc.summary = pipeline.summarise_policy(full_text, doc.payer_name, doc.title)
            except Exception as exc:
                logger.warning("Summary generation failed: %s", exc)

        # ── Step 3: Chunk + embed full document ────────────────────────────
        policy_chunks = chunk_policy_document(
            full_text=full_text,
            doc_id=str(doc_id),
            payer_name=doc.payer_name,
            document_type=doc.document_type.value,
            category=doc.category.value,
            policy_number=doc.policy_number,
            icd_codes=doc.icd_codes or [],
            cpt_codes=doc.cpt_codes or [],
        )
        point_ids = upsert_policy_chunks(policy_chunks, str(doc_id))
        stats["policy_chunks"] = len(policy_chunks)
        doc.qdrant_point_ids = point_ids

        # ── Step 4: Process sections ───────────────────────────────────────
        for ext_section in extracted.sections:
            try:
                sec_id = uuid.uuid4()
                db_section = PolicySection(
                    id=sec_id,
                    document_id=doc_id,
                    section_type=ext_section.section_type,
                    section_title=ext_section.section_title,
                    section_number=ext_section.section_number,
                    text=ext_section.text,
                    page_number=ext_section.page_number,
                )
                db.add(db_section)

                from app.config import get_settings
                section_chunks = chunk_policy_section(
                    section_text=ext_section.text,
                    section_type=ext_section.section_type,
                    section_title=ext_section.section_title,
                    section_number=ext_section.section_number,
                    doc_id=str(doc_id),
                    section_id=str(sec_id),
                    payer_name=doc.payer_name,
                    page_number=ext_section.page_number,
                    cpt_codes=ext_section.cpt_codes,
                    icd_codes=ext_section.icd_codes,
                )
                sec_point_ids = upsert_policy_chunks(
                    section_chunks,
                    str(doc_id),
                    collection=get_settings().qdrant_collection_criteria,
                )
                if sec_point_ids:
                    db_section.qdrant_point_id = sec_point_ids[0]

                stats["section_chunks"] += len(section_chunks)
                stats["sections_found"] += 1

            except Exception as exc:
                logger.error("Error indexing section %s: %s", ext_section.section_type, exc)
                stats["errors"].append(f"section:{ext_section.section_type}:{exc}")

        # ── Step 5: Mark indexed ───────────────────────────────────────────
        doc.is_indexed = True
        doc.indexed_at = datetime.now(timezone.utc)

        await db.flush()
        logger.info(
            "Indexed policy '%s' [%s]: %d chunks, %d sections",
            doc.title,
            doc.payer_name,
            stats["policy_chunks"],
            stats["sections_found"],
        )

    except Exception as exc:
        logger.error("Fatal indexing error for %s: %s", doc_id, exc)
        stats["errors"].append(str(exc))
        raise

    return stats


async def reindex_policy_document(db: AsyncSession, doc_id: uuid.UUID, file_path: str) -> dict:
    """Delete existing vectors and re-index from scratch."""
    from sqlalchemy import delete

    delete_policy_vectors(str(doc_id))
    await db.execute(delete(PolicySection).where(PolicySection.document_id == doc_id))

    return await index_policy_document(db, doc_id, file_path)
