"""
Healthcare payer policy PDF extractor using pdfplumber.
Extracts structured content: policy sections, medical codes, criteria.
Mirrors Ensemble Health Partners' document processing pipeline.
"""
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Patterns to detect healthcare-specific sections
SECTION_PATTERNS = {
    "coverage_criteria": re.compile(
        r"(coverage\s+criteria|medical\s+necessity\s+criteria|covered\s+indications?)", re.I
    ),
    "prior_authorization": re.compile(
        r"(prior\s+auth(?:orization)?|preauth(?:orization)?|pre-certification)", re.I
    ),
    "diagnosis_codes": re.compile(
        r"(diagnosis\s+codes?|icd-?10|icd-?9|applicable\s+codes?)", re.I
    ),
    "procedure_codes": re.compile(
        r"(procedure\s+codes?|cpt\s+codes?|hcpcs\s+codes?)", re.I
    ),
    "documentation": re.compile(
        r"(required\s+documentation|supporting\s+documentation|clinical\s+documentation)", re.I
    ),
    "exclusions": re.compile(
        r"(exclusions?|non-covered|not\s+covered|limitations?)", re.I
    ),
    "appeals": re.compile(
        r"(appeal|grievance|reconsideration|redetermination)", re.I
    ),
    "definitions": re.compile(
        r"(definitions?|glossary|terms\s+and\s+definitions)", re.I
    ),
}

# Medical code patterns
ICD10_PATTERN = re.compile(r"\b([A-Z]\d{2}(?:\.\d{1,4})?)\b")
CPT_PATTERN = re.compile(r"\b(\d{5}[A-Z0-9]?)\b")
HCPCS_PATTERN = re.compile(r"\b([A-Z]\d{4})\b")


@dataclass
class ExtractedSection:
    section_type: str
    section_title: str
    section_number: str
    text: str
    page_number: int
    icd_codes: list[str] = field(default_factory=list)
    cpt_codes: list[str] = field(default_factory=list)
    hcpcs_codes: list[str] = field(default_factory=list)


@dataclass
class ExtractedPolicy:
    pages: list[dict]
    sections: list[ExtractedSection]
    all_icd_codes: list[str]
    all_cpt_codes: list[str]
    all_hcpcs_codes: list[str]
    detected_payer: Optional[str]
    policy_number: Optional[str]
    effective_date: Optional[str]


class HealthcarePDFExtractor:
    """
    Extracts healthcare policy content from PDF documents.

    Identifies:
    - Policy sections (coverage criteria, prior auth, exclusions)
    - Medical codes (ICD-10, CPT, HCPCS)
    - Policy metadata (payer name, policy number, effective date)
    """

    def extract(self, file_path: str) -> ExtractedPolicy:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._extract_pdf(file_path)
        elif suffix in (".docx", ".doc"):
            return self._extract_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use PDF or DOCX.")

    def _extract_pdf(self, file_path: str) -> ExtractedPolicy:
        import pdfplumber

        pages: list[dict] = []
        all_text = ""

        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                tables = page.extract_tables()
                table_texts = []
                for table in tables:
                    for row in table:
                        if row:
                            table_texts.append(" | ".join(str(c) for c in row if c))
                page_text = text + ("\n" + "\n".join(table_texts) if table_texts else "")
                pages.append({"page_num": i + 1, "text": page_text, "tables": len(tables)})
                all_text += page_text + "\n"

        return self._process_extracted_text(pages, all_text)

    def _extract_docx(self, file_path: str) -> ExtractedPolicy:
        from docx import Document

        doc = Document(file_path)
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        pages = [{"page_num": 1, "text": full_text, "tables": len(doc.tables)}]
        return self._process_extracted_text(pages, full_text)

    def _process_extracted_text(
        self, pages: list[dict], full_text: str
    ) -> ExtractedPolicy:
        sections = self._detect_sections(pages)
        all_icd = list(set(ICD10_PATTERN.findall(full_text)))
        all_cpt = list(set(CPT_PATTERN.findall(full_text)))
        all_hcpcs = list(set(HCPCS_PATTERN.findall(full_text)))

        payer = self._detect_payer(full_text)
        policy_number = self._detect_policy_number(full_text)
        effective_date = self._detect_effective_date(full_text)

        return ExtractedPolicy(
            pages=pages,
            sections=sections,
            all_icd_codes=all_icd,
            all_cpt_codes=all_cpt,
            all_hcpcs_codes=all_hcpcs,
            detected_payer=payer,
            policy_number=policy_number,
            effective_date=effective_date,
        )

    def _detect_sections(self, pages: list[dict]) -> list[ExtractedSection]:
        sections: list[ExtractedSection] = []
        section_num_pat = re.compile(r"^(\d+\.?\d*\.?\d*)\s+(.+)$", re.MULTILINE)

        for page_data in pages:
            text = page_data["text"]
            page_num = page_data["page_num"]

            for section_type, pattern in SECTION_PATTERNS.items():
                if pattern.search(text):
                    # Find the matching block
                    match = pattern.search(text)
                    if match:
                        start = max(0, match.start() - 50)
                        end = min(len(text), match.end() + 800)
                        snippet = text[start:end]

                        # Find section number
                        num_match = section_num_pat.search(text[:match.start()])
                        sec_number = num_match.group(1) if num_match else ""
                        sec_title = match.group(0).strip()

                        sections.append(ExtractedSection(
                            section_type=section_type,
                            section_title=sec_title,
                            section_number=sec_number,
                            text=snippet,
                            page_number=page_num,
                            icd_codes=list(set(ICD10_PATTERN.findall(snippet))),
                            cpt_codes=list(set(CPT_PATTERN.findall(snippet))),
                            hcpcs_codes=list(set(HCPCS_PATTERN.findall(snippet))),
                        ))
        return sections

    def _detect_payer(self, text: str) -> Optional[str]:
        payer_patterns = [
            r"(Aetna|UnitedHealth(?:care)?|Cigna|Humana|Anthem|BCBS|Blue Cross|Blue Shield"
            r"|Centene|Molina|WellCare|CareSource|Oscar Health|Bright Health)",
        ]
        for pat in payer_patterns:
            m = re.search(pat, text, re.I)
            if m:
                return m.group(0)
        return None

    def _detect_policy_number(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:policy\s+(?:number|no\.?|#)\s*[:.]?\s*)([A-Z0-9\-]+)",
            r"(?:document\s+(?:number|no\.?|#)\s*[:.]?\s*)([A-Z0-9\-]+)",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.I)
            if m:
                return m.group(1).strip()
        return None

    def _detect_effective_date(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:effective\s+date\s*[:.]?\s*)(\d{1,2}/\d{1,2}/\d{2,4})",
            r"(?:effective\s+date\s*[:.]?\s*)(\w+ \d+, \d{4})",
            r"(?:effective\s*:\s*)(\d{4}-\d{2}-\d{2})",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.I)
            if m:
                return m.group(1).strip()
        return None
