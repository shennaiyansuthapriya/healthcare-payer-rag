"""Pytest fixtures for healthcare-payer-rag tests."""
import asyncio
import uuid
from datetime import date
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db.session import get_async_session
from app.main import create_app
from app.models.base import Base
from app.models.policy import (
    DocumentType,
    PayerType,
    PolicyCategory,
    PolicyDocument,
    PolicyStatus,
)

TEST_DB_URL = "sqlite+aiosqlite:///./test_healthcare.db"


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def test_engine():
    engine = create_async_engine(TEST_DB_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def db(test_engine) -> AsyncGenerator[AsyncSession, None]:
    session_factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture
async def client(db: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    app = create_app()
    app.dependency_overrides[get_async_session] = lambda: db
    async with AsyncClient(app=app, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def sample_policy_data() -> dict:
    return {
        "payer_name": "Aetna",
        "payer_type": PayerType.COMMERCIAL,
        "title": "Aetna Clinical Policy Bulletin: Lumbar MRI Coverage",
        "document_type": DocumentType.CLINICAL_POLICY,
        "category": PolicyCategory.CLINICAL_CRITERIA,
        "policy_number": "CPB-0148",
        "version": "2024.1",
        "effective_date": date(2024, 1, 1),
        "expiry_date": date(2024, 12, 31),
        "icd_codes": ["M51.16", "M51.17", "M47.816"],
        "cpt_codes": ["72148", "72158"],
        "hcpcs_codes": [],
    }


@pytest_asyncio.fixture
async def saved_policy(db: AsyncSession, sample_policy_data: dict) -> PolicyDocument:
    doc = PolicyDocument(
        id=uuid.uuid4(),
        status=PolicyStatus.ACTIVE,
        is_indexed=False,
        **sample_policy_data,
    )
    db.add(doc)
    await db.flush()
    return doc
