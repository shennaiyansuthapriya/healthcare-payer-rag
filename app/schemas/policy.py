"""Pydantic v2 schemas for policy documents."""
import uuid
from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.policy import DocumentType, PayerType, PolicyCategory, PolicyStatus


class PolicyDocumentCreate(BaseModel):
    payer_name: str = Field(..., min_length=2, max_length=300)
    payer_type: PayerType = PayerType.COMMERCIAL
    payer_id: Optional[str] = Field(None, max_length=50)
    title: str = Field(..., min_length=3, max_length=500)
    document_type: DocumentType = DocumentType.OTHER
    category: PolicyCategory = PolicyCategory.OTHER
    policy_number: Optional[str] = Field(None, max_length=100)
    version: Optional[str] = Field(None, max_length=50)
    effective_date: Optional[date] = None
    expiry_date: Optional[date] = None
    icd_codes: list[str] = Field(default_factory=list)
    cpt_codes: list[str] = Field(default_factory=list)
    hcpcs_codes: list[str] = Field(default_factory=list)


class PolicyDocumentUpdate(BaseModel):
    payer_name: Optional[str] = Field(None, min_length=2, max_length=300)
    payer_type: Optional[PayerType] = None
    title: Optional[str] = Field(None, min_length=3, max_length=500)
    document_type: Optional[DocumentType] = None
    category: Optional[PolicyCategory] = None
    status: Optional[PolicyStatus] = None
    policy_number: Optional[str] = Field(None, max_length=100)
    version: Optional[str] = Field(None, max_length=50)
    effective_date: Optional[date] = None
    expiry_date: Optional[date] = None
    review_date: Optional[date] = None
    icd_codes: Optional[list[str]] = None
    cpt_codes: Optional[list[str]] = None
    hcpcs_codes: Optional[list[str]] = None


class PolicySectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    section_type: str
    section_title: Optional[str]
    section_number: Optional[str]
    text: str
    page_number: Optional[int]
    created_at: datetime


class PolicyDocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    payer_name: str
    payer_type: PayerType
    payer_id: Optional[str]
    title: str
    document_type: DocumentType
    category: PolicyCategory
    status: PolicyStatus
    policy_number: Optional[str]
    version: Optional[str]
    effective_date: Optional[date]
    expiry_date: Optional[date]
    icd_codes: Optional[list]
    cpt_codes: Optional[list]
    hcpcs_codes: Optional[list]
    file_name: Optional[str]
    page_count: Optional[int]
    is_indexed: bool
    indexed_at: Optional[datetime]
    summary: Optional[str]
    created_at: datetime
    updated_at: datetime


class PolicyDocumentDetailResponse(PolicyDocumentResponse):
    sections: list[PolicySectionResponse] = []


class AuthGuidelineResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    payer_name: str
    procedure_name: str
    cpt_code: Optional[str]
    icd_codes_required: Optional[list]
    requires_auth: bool
    auth_criteria_text: Optional[str]
    documentation_required: Optional[str]
    typical_approval_days: Optional[int]
    denial_reasons: Optional[list]
    created_at: datetime


class PaginatedPolicies(BaseModel):
    items: list[PolicyDocumentResponse]
    total: int
    page: int
    page_size: int
    pages: int
