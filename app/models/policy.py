"""
Healthcare payer policy models.
Mirrors Ensemble Health Partners' payer policy knowledge base schema:
- PolicyDocument: full payer policy PDF metadata
- PolicySection: section-level extracted content
- AuthorizationGuideline: prior auth requirements per payer+procedure
- SearchAuditLog: query tracking for compliance
"""
import enum
import uuid
from datetime import date, datetime
from typing import Optional

from sqlalchemy import (
    BigInteger, Boolean, Date, DateTime, Enum, Float,
    ForeignKey, Index, Integer, String, Text, func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import TimeStampedModel


class PolicyCategory(str, enum.Enum):
    MEDICAL_COVERAGE = "medical_coverage"
    PRIOR_AUTHORIZATION = "prior_authorization"
    CLINICAL_CRITERIA = "clinical_criteria"
    CODING_GUIDELINES = "coding_guidelines"
    APPEALS_GRIEVANCES = "appeals_grievances"
    FORMULARY = "formulary"
    NETWORK = "network"
    BILLING_CODING = "billing_coding"
    OTHER = "other"


class PayerType(str, enum.Enum):
    COMMERCIAL = "commercial"
    MEDICARE = "medicare"
    MEDICAID = "medicaid"
    MEDICARE_ADVANTAGE = "medicare_advantage"
    TRICARE = "tricare"
    OTHER = "other"


class PolicyStatus(str, enum.Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    UNDER_REVIEW = "under_review"
    ARCHIVED = "archived"


class DocumentType(str, enum.Enum):
    COVERAGE_POLICY = "coverage_policy"
    CLINICAL_POLICY = "clinical_policy"
    AUTHORIZATION_CRITERIA = "authorization_criteria"
    CODING_GUIDELINE = "coding_guideline"
    MEMBER_HANDBOOK = "member_handbook"
    PROVIDER_MANUAL = "provider_manual"
    OTHER = "other"


class PolicyDocument(TimeStampedModel):
    __tablename__ = "policy_documents"

    # Payer info
    payer_name: Mapped[str] = mapped_column(String(300), nullable=False, index=True)
    payer_type: Mapped[PayerType] = mapped_column(
        Enum(PayerType), default=PayerType.COMMERCIAL, nullable=False, index=True
    )
    payer_id: Mapped[Optional[str]] = mapped_column(String(50), index=True)

    # Document metadata
    title: Mapped[str] = mapped_column(String(500), nullable=False, index=True)
    document_type: Mapped[DocumentType] = mapped_column(
        Enum(DocumentType), default=DocumentType.OTHER, nullable=False, index=True
    )
    category: Mapped[PolicyCategory] = mapped_column(
        Enum(PolicyCategory), default=PolicyCategory.OTHER, nullable=False, index=True
    )
    status: Mapped[PolicyStatus] = mapped_column(
        Enum(PolicyStatus), default=PolicyStatus.ACTIVE, nullable=False, index=True
    )
    policy_number: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    version: Mapped[Optional[str]] = mapped_column(String(50))

    # Dates
    effective_date: Mapped[Optional[date]] = mapped_column(Date, index=True)
    expiry_date: Mapped[Optional[date]] = mapped_column(Date, index=True)
    review_date: Mapped[Optional[date]] = mapped_column(Date)

    # Medical codes covered
    icd_codes: Mapped[Optional[list]] = mapped_column(JSONB, default=list)
    cpt_codes: Mapped[Optional[list]] = mapped_column(JSONB, default=list)
    hcpcs_codes: Mapped[Optional[list]] = mapped_column(JSONB, default=list)

    # File
    file_path: Mapped[Optional[str]] = mapped_column(String(1000))
    file_name: Mapped[Optional[str]] = mapped_column(String(500))
    file_size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger)
    page_count: Mapped[Optional[int]] = mapped_column(Integer)

    # Indexing
    qdrant_point_ids: Mapped[Optional[list]] = mapped_column(JSONB, default=list)
    is_indexed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    # Content
    raw_text: Mapped[Optional[str]] = mapped_column(Text)
    summary: Mapped[Optional[str]] = mapped_column(Text)
    extra_metadata: Mapped[Optional[dict]] = mapped_column(JSONB, default=dict)

    # Relationships
    sections: Mapped[list["PolicySection"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    auth_guidelines: Mapped[list["AuthorizationGuideline"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    audit_logs: Mapped[list["SearchAuditLog"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_policy_payer_type", "payer_name", "payer_type"),
        Index("ix_policy_effective", "effective_date", "status"),
    )

    def __repr__(self) -> str:
        return f"<PolicyDocument {self.payer_name!r} — {self.title!r}>"


class PolicySection(TimeStampedModel):
    __tablename__ = "policy_sections"

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("policy_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    section_number: Mapped[Optional[str]] = mapped_column(String(50))
    section_title: Mapped[Optional[str]] = mapped_column(String(500))
    section_type: Mapped[str] = mapped_column(String(100), default="general")
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer)
    qdrant_point_id: Mapped[Optional[str]] = mapped_column(String(100), index=True)

    document: Mapped["PolicyDocument"] = relationship(back_populates="sections")


class AuthorizationGuideline(TimeStampedModel):
    __tablename__ = "authorization_guidelines"

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("policy_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    payer_name: Mapped[str] = mapped_column(String(300), nullable=False, index=True)
    procedure_name: Mapped[str] = mapped_column(String(500), nullable=False)
    cpt_code: Mapped[Optional[str]] = mapped_column(String(20), index=True)
    icd_codes_required: Mapped[Optional[list]] = mapped_column(JSONB, default=list)
    requires_auth: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    auth_criteria_text: Mapped[Optional[str]] = mapped_column(Text)
    documentation_required: Mapped[Optional[str]] = mapped_column(Text)
    typical_approval_days: Mapped[Optional[int]] = mapped_column(Integer)
    denial_reasons: Mapped[Optional[list]] = mapped_column(JSONB, default=list)

    document: Mapped["PolicyDocument"] = relationship(back_populates="auth_guidelines")

    __table_args__ = (
        Index("ix_auth_payer_cpt", "payer_name", "cpt_code"),
    )


class SearchAuditLog(TimeStampedModel):
    __tablename__ = "search_audit_logs"

    document_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("policy_documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    answer_text: Mapped[Optional[str]] = mapped_column(Text)
    retrieved_nodes: Mapped[Optional[list]] = mapped_column(JSONB, default=list)
    reranked_nodes: Mapped[Optional[list]] = mapped_column(JSONB, default=list)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer)
    user_email: Mapped[Optional[str]] = mapped_column(String(255), index=True)
    payer_filter: Mapped[Optional[str]] = mapped_column(String(300))
    cpt_filter: Mapped[Optional[str]] = mapped_column(String(20))
    extra: Mapped[Optional[dict]] = mapped_column(JSONB, default=dict)

    document: Mapped[Optional["PolicyDocument"]] = relationship(back_populates="audit_logs")
