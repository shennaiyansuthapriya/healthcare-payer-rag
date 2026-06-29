"""
LlamaIndex node parser for healthcare policy documents.
Uses SentenceSplitter for semantic chunking with metadata enrichment.
"""
import logging
from typing import Optional

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, TextNode

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


def get_policy_node_parser() -> SentenceSplitter:
    """
    Returns a LlamaIndex SentenceSplitter configured for healthcare policy docs.
    Uses smaller chunks (512 tokens) to preserve medical criteria granularity.
    """
    return SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        paragraph_separator="\n\n",
        secondary_chunking_regex="[.!?]",
    )


def create_llamaindex_document(
    text: str,
    doc_id: str,
    metadata: dict,
) -> Document:
    """Wrap extracted text in a LlamaIndex Document with policy metadata."""
    return Document(
        doc_id=doc_id,
        text=text,
        metadata=metadata,
        excluded_llm_metadata_keys=["raw_text_preview"],
        excluded_embed_metadata_keys=["doc_id"],
    )


def chunk_policy_document(
    full_text: str,
    doc_id: str,
    payer_name: str,
    document_type: str,
    category: str,
    policy_number: Optional[str] = None,
    icd_codes: Optional[list[str]] = None,
    cpt_codes: Optional[list[str]] = None,
) -> list[dict]:
    """
    Chunk a full policy document text into LlamaIndex nodes.
    Returns a list of dicts for upsert into Qdrant.
    """
    parser = get_policy_node_parser()

    document = create_llamaindex_document(
        text=full_text,
        doc_id=doc_id,
        metadata={
            "doc_id": doc_id,
            "payer_name": payer_name,
            "document_type": document_type,
            "category": category,
            "policy_number": policy_number or "",
            "icd_codes": ",".join(icd_codes or []),
            "cpt_codes": ",".join(cpt_codes or []),
        },
    )

    nodes = parser.get_nodes_from_documents([document])

    chunks: list[dict] = []
    for i, node in enumerate(nodes):
        chunks.append({
            "text": node.text,
            "chunk_index": i,
            "total_chunks": len(nodes),
            "node_id": node.node_id,
            "doc_id": doc_id,
            "payer_name": payer_name,
            "document_type": document_type,
            "category": category,
            "policy_number": policy_number or "",
            "icd_codes": icd_codes or [],
            "cpt_codes": cpt_codes or [],
            "chunk_type": "full_text",
        })

    logger.info("Chunked doc %s into %d nodes", doc_id, len(chunks))
    return chunks


def chunk_policy_section(
    section_text: str,
    section_type: str,
    section_title: str,
    section_number: str,
    doc_id: str,
    section_id: str,
    payer_name: str,
    page_number: int = 0,
    cpt_codes: Optional[list[str]] = None,
    icd_codes: Optional[list[str]] = None,
) -> list[dict]:
    """Chunk a single policy section into nodes."""
    parser = get_policy_node_parser()

    document = create_llamaindex_document(
        text=section_text,
        doc_id=section_id,
        metadata={
            "doc_id": doc_id,
            "section_id": section_id,
            "section_type": section_type,
            "section_title": section_title,
            "section_number": section_number,
            "payer_name": payer_name,
            "page_number": page_number,
            "cpt_codes": ",".join(cpt_codes or []),
            "icd_codes": ",".join(icd_codes or []),
        },
    )

    nodes = parser.get_nodes_from_documents([document])

    return [
        {
            "text": node.text,
            "chunk_index": i,
            "total_chunks": len(nodes),
            "node_id": node.node_id,
            "doc_id": doc_id,
            "section_id": section_id,
            "section_type": section_type,
            "section_title": section_title,
            "section_number": section_number,
            "payer_name": payer_name,
            "page_number": page_number,
            "cpt_codes": cpt_codes or [],
            "icd_codes": icd_codes or [],
            "chunk_type": "section",
        }
        for i, node in enumerate(nodes)
    ]
