"""Pydantic v2 schemas for healthcare policy search."""
from typing import Optional

from pydantic import BaseModel, Field

from app.models.policy import PolicyCategory, PayerType


class PolicySearchRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000)
    payer_name: Optional[str] = None
    cpt_code: Optional[str] = Field(None, max_length=10)
    icd_code: Optional[str] = Field(None, max_length=10)
    category: Optional[PolicyCategory] = None
    query_type: str = Field("policy_qa", pattern="^(policy_qa|prior_auth|denial_analysis)$")
    user_email: Optional[str] = None


class PriorAuthRequest(BaseModel):
    payer_name: str = Field(..., min_length=2)
    procedure_name: str = Field(..., min_length=3)
    cpt_code: str = Field(..., min_length=5, max_length=10)
    icd_codes: list[str] = Field(..., min_length=1)
    user_email: Optional[str] = None


class CitationResponse(BaseModel):
    payer_name: str
    policy_number: Optional[str]
    section_title: Optional[str]
    section_type: Optional[str]
    cpt_codes: list[str] = []
    cohere_relevance_score: float
    rank: int


class RetrievedNodeResponse(BaseModel):
    text: str
    payload: dict
    qdrant_score: float


class RerankedNodeResponse(BaseModel):
    text: str
    payer_name: str
    section_type: str
    cohere_relevance_score: float
    rank: int


class PolicySearchResponse(BaseModel):
    question: str
    answer: str
    query_type: str
    citations: list[CitationResponse]
    retrieved_nodes: list[RetrievedNodeResponse]
    reranked_nodes: list[RerankedNodeResponse]
    latency_ms: int
    model: str = "gpt-4o-2024-08-06"


class PriorAuthResponse(BaseModel):
    payer_name: str
    procedure_name: str
    cpt_code: str
    icd_codes: list[str]
    authorization_analysis: str
    citations: list[CitationResponse]
