"""
Seed sample payer policies into the database for demo purposes.
No actual PDF files required — creates metadata-only records.
"""
import asyncio
import logging
import uuid
from datetime import date

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SAMPLE_POLICIES = [
    {
        "payer_name": "Aetna",
        "payer_type": "commercial",
        "title": "Clinical Policy Bulletin: MRI of the Lumbar Spine",
        "document_type": "clinical_policy",
        "category": "clinical_criteria",
        "policy_number": "CPB-0148",
        "version": "2024.3",
        "effective_date": date(2024, 1, 1),
        "expiry_date": date(2024, 12, 31),
        "icd_codes": ["M51.16", "M51.17", "M47.816", "M54.5"],
        "cpt_codes": ["72148", "72158", "72149"],
        "hcpcs_codes": [],
    },
    {
        "payer_name": "UnitedHealthcare",
        "payer_type": "commercial",
        "title": "Prior Authorization Criteria: Continuous Glucose Monitoring",
        "document_type": "authorization_criteria",
        "category": "prior_authorization",
        "policy_number": "UHC-DME-0052",
        "version": "2024.1",
        "effective_date": date(2024, 3, 1),
        "expiry_date": date(2025, 2, 28),
        "icd_codes": ["E10.649", "E11.649", "E11.65"],
        "cpt_codes": ["95249", "95250", "95251"],
        "hcpcs_codes": ["A9276", "A9277", "A9278"],
    },
    {
        "payer_name": "Cigna",
        "payer_type": "commercial",
        "title": "Coverage Policy: Total Hip Arthroplasty Medical Necessity",
        "document_type": "coverage_policy",
        "category": "medical_coverage",
        "policy_number": "CIGNA-MS-0331",
        "version": "2024.2",
        "effective_date": date(2024, 2, 1),
        "expiry_date": date(2024, 12, 31),
        "icd_codes": ["M16.11", "M16.12", "M16.9"],
        "cpt_codes": ["27130", "27132", "27134"],
        "hcpcs_codes": [],
    },
    {
        "payer_name": "Humana",
        "payer_type": "medicare_advantage",
        "title": "Medicare Advantage Coverage: Cardiac Stress Testing",
        "document_type": "coverage_policy",
        "category": "medical_coverage",
        "policy_number": "HUMANA-MA-CARD-0021",
        "version": "2024.1",
        "effective_date": date(2024, 1, 1),
        "expiry_date": date(2024, 12, 31),
        "icd_codes": ["I25.10", "Z82.49", "R07.9"],
        "cpt_codes": ["93000", "93015", "93016", "93017", "93018"],
        "hcpcs_codes": [],
    },
    {
        "payer_name": "Anthem Blue Cross",
        "payer_type": "commercial",
        "title": "Clinical Policy: Biologics for Rheumatoid Arthritis",
        "document_type": "clinical_policy",
        "category": "prior_authorization",
        "policy_number": "ANTHEM-RX-0089",
        "version": "2024.4",
        "effective_date": date(2024, 4, 1),
        "expiry_date": date(2024, 12, 31),
        "icd_codes": ["M05.70", "M05.79", "M06.00", "M06.09"],
        "cpt_codes": ["J0129", "J0135", "J0717"],
        "hcpcs_codes": ["J0129", "J0135"],
    },
    {
        "payer_name": "Molina Healthcare",
        "payer_type": "medicaid",
        "title": "Medicaid Coverage: Behavioral Health Services",
        "document_type": "coverage_policy",
        "category": "medical_coverage",
        "policy_number": "MOLINA-BH-0014",
        "version": "2024.1",
        "effective_date": date(2024, 1, 1),
        "expiry_date": date(2024, 12, 31),
        "icd_codes": ["F32.9", "F33.0", "F41.1", "F40.10"],
        "cpt_codes": ["90791", "90834", "90837", "90847"],
        "hcpcs_codes": [],
    },
]


async def seed() -> None:
    from app.db.session import async_session_ctx, create_tables
    from app.models.policy import (
        DocumentType, PayerType, PolicyCategory, PolicyDocument, PolicyStatus
    )
    from sqlalchemy import func, select

    await create_tables()

    async with async_session_ctx() as db:
        count_result = await db.execute(select(func.count()).select_from(PolicyDocument))
        existing = count_result.scalar_one()
        if existing > 0:
            logger.info("Database already has %d policy records — skipping seed", existing)
            return

        for data in SAMPLE_POLICIES:
            payer_type_str = data.pop("payer_type")
            document_type_str = data.pop("document_type")
            category_str = data.pop("category")

            doc = PolicyDocument(
                id=uuid.uuid4(),
                payer_type=PayerType(payer_type_str),
                document_type=DocumentType(document_type_str),
                category=PolicyCategory(category_str),
                status=PolicyStatus.ACTIVE,
                is_indexed=False,
                **data,
            )
            db.add(doc)
            logger.info("Seeded: [%s] %s", doc.payer_name, doc.title)

    logger.info("Seeded %d sample payer policies", len(SAMPLE_POLICIES))


if __name__ == "__main__":
    asyncio.run(seed())
