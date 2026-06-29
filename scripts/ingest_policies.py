"""
Bulk payer policy ingestion script.
Usage:
    python scripts/ingest_policies.py --dir ./sample_data/pdfs --payer Aetna
    python scripts/ingest_policies.py --file ./policies/aetna_mri_policy.pdf --payer Aetna --type clinical_policy
"""
import argparse
import asyncio
import logging
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


async def ingest_file(
    file_path: Path,
    payer_name: str,
    document_type: str,
    category: str,
) -> None:
    from app.db.session import async_session_ctx
    from app.models.policy import DocumentType, PolicyCategory, PolicyDocument, PolicyStatus
    from app.services.policy_service import trigger_indexing

    try:
        dt = DocumentType(document_type)
    except ValueError:
        dt = DocumentType.OTHER
    try:
        cat = PolicyCategory(category)
    except ValueError:
        cat = PolicyCategory.OTHER

    async with async_session_ctx() as db:
        doc = PolicyDocument(
            id=uuid.uuid4(),
            payer_name=payer_name,
            title=file_path.stem.replace("_", " ").title(),
            document_type=dt,
            category=cat,
            file_path=str(file_path),
            file_name=file_path.name,
            file_size_bytes=file_path.stat().st_size,
            status=PolicyStatus.ACTIVE,
            is_indexed=False,
        )
        db.add(doc)
        await db.flush()
        logger.info("Created policy record: %s [%s]", doc.title, doc.id)

        stats = await trigger_indexing(db, doc.id)
        logger.info(
            "Indexed policy '%s': %d chunks, %d sections, %d errors",
            doc.title,
            stats["policy_chunks"],
            stats["sections_found"],
            len(stats["errors"]),
        )


async def ingest_directory(args: argparse.Namespace) -> None:
    dir_path = Path(args.dir)
    if not dir_path.exists():
        logger.error("Directory not found: %s", dir_path)
        return

    files = list(dir_path.glob("*.pdf")) + list(dir_path.glob("*.docx"))
    if not files:
        logger.warning("No PDF or DOCX files in %s", dir_path)
        return

    logger.info("Found %d policy files to ingest", len(files))
    for f in files:
        try:
            await ingest_file(f, args.payer, args.type, args.category)
        except Exception as exc:
            logger.error("Failed to ingest %s: %s", f.name, exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk payer policy ingestion")
    parser.add_argument("--dir", help="Directory containing policy PDFs")
    parser.add_argument("--file", help="Single policy file")
    parser.add_argument("--payer", default="Unknown Payer", help="Payer name (e.g., Aetna)")
    parser.add_argument("--type", default="other", help="Document type (clinical_policy, coverage_policy, ...)")
    parser.add_argument("--category", default="other", help="Policy category (clinical_criteria, prior_authorization, ...)")
    args = parser.parse_args()

    if args.file:
        asyncio.run(ingest_file(Path(args.file), args.payer, args.type, args.category))
    elif args.dir:
        asyncio.run(ingest_directory(args))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
