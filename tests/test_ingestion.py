"""Tests for PDF extraction and LlamaIndex chunking pipeline."""
import pytest

from app.ingestion.chunker import chunk_policy_document, chunk_policy_section
from app.ingestion.pdf_extractor import (
    SECTION_PATTERNS,
    ICD10_PATTERN,
    CPT_PATTERN,
    HealthcarePDFExtractor,
)


# ── Chunker tests ──────────────────────────────────────────────────────────────

def test_chunk_policy_document_basic():
    text = "Aetna covers lumbar MRI (CPT 72148) when medically necessary. " * 40
    chunks = chunk_policy_document(
        full_text=text,
        doc_id="test-doc-001",
        payer_name="Aetna",
        document_type="clinical_policy",
        category="clinical_criteria",
        policy_number="CPB-0148",
        cpt_codes=["72148"],
    )
    assert len(chunks) >= 1
    for c in chunks:
        assert "text" in c
        assert c["payer_name"] == "Aetna"
        assert c["doc_id"] == "test-doc-001"
        assert c["policy_number"] == "CPB-0148"
        assert "chunk_type" in c


def test_chunk_policy_section():
    section_text = "Prior authorization is required for CPT 72148 when... " * 20
    chunks = chunk_policy_section(
        section_text=section_text,
        section_type="prior_authorization",
        section_title="Prior Authorization Requirements",
        section_number="4.1",
        doc_id="test-doc-001",
        section_id="sec-001",
        payer_name="Cigna",
        page_number=3,
        cpt_codes=["72148"],
    )
    assert len(chunks) >= 1
    assert all(c["section_type"] == "prior_authorization" for c in chunks)
    assert all(c["payer_name"] == "Cigna" for c in chunks)
    assert all(c["chunk_type"] == "section" for c in chunks)


def test_chunk_returns_sequential_indices():
    text = "Medical necessity criteria. " * 100
    chunks = chunk_policy_document(text, "doc-x", "UHC", "coverage_policy", "medical_coverage")
    indices = [c["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))
    assert all(c["total_chunks"] == len(chunks) for c in chunks)


# ── Medical code pattern tests ─────────────────────────────────────────────────

def test_icd10_pattern_detects_codes():
    text = "Applicable ICD-10 codes: M51.16, M47.816, S13.4XXA, Z23"
    found = ICD10_PATTERN.findall(text)
    assert "M51.16" in found
    assert "M47.816" in found


def test_cpt_pattern_detects_codes():
    text = "CPT codes: 72148, 72158, 99213, 00100"
    found = CPT_PATTERN.findall(text)
    assert "72148" in found
    assert "72158" in found


def test_section_pattern_prior_auth():
    text = "Section 4: Prior Authorization Requirements for advanced imaging"
    assert SECTION_PATTERNS["prior_authorization"].search(text)


def test_section_pattern_exclusions():
    text = "Exclusions: This policy does not cover experimental procedures."
    assert SECTION_PATTERNS["exclusions"].search(text)


# ── Extractor edge cases ───────────────────────────────────────────────────────

def test_extractor_rejects_unsupported_format():
    extractor = HealthcarePDFExtractor()
    with pytest.raises(ValueError, match="Unsupported"):
        extractor.extract("/tmp/file.xlsx")


def test_extractor_raises_on_missing_file():
    extractor = HealthcarePDFExtractor()
    with pytest.raises(FileNotFoundError):
        extractor.extract("/nonexistent/policy.pdf")
