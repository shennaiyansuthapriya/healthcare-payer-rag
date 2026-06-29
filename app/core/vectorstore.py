"""
Qdrant vector store management.
Mirrors Ensemble Health Partners' vector search infrastructure.

Two collections:
  - payer_policies: full document chunks (broad policy retrieval)
  - clinical_criteria: section-level clinical criteria (precise retrieval)
"""
import logging
import uuid
from functools import lru_cache
from typing import Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Return singleton Qdrant client."""
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
    )
    logger.info("Qdrant client connected at %s", settings.qdrant_url)
    return client


def ensure_collections() -> None:
    """Create Qdrant collections if they don't exist."""
    client = get_qdrant_client()
    for collection_name in [
        settings.qdrant_collection_policies,
        settings.qdrant_collection_criteria,
    ]:
        existing = [c.name for c in client.get_collections().collections]
        if collection_name not in existing:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=settings.qdrant_vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection: %s", collection_name)


def get_embedding_model() -> OpenAIEmbedding:
    return OpenAIEmbedding(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
        dimensions=settings.qdrant_vector_size,
    )


def get_policies_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.qdrant_collection_policies,
    )


def get_criteria_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.qdrant_collection_criteria,
    )


def upsert_policy_chunks(
    chunks: list[dict],
    doc_id: str,
    collection: str = None,
) -> list[str]:
    """
    Embed and upsert document chunks into Qdrant.
    Returns list of Qdrant point IDs.
    """
    collection = collection or settings.qdrant_collection_policies
    embed_model = get_embedding_model()
    client = get_qdrant_client()

    texts = [c["text"] for c in chunks]
    embeddings = embed_model.get_text_embedding_batch(texts, show_progress=True)

    point_ids: list[str] = []
    points: list[PointStruct] = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        point_id = str(uuid.uuid4())
        point_ids.append(point_id)
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    "doc_id": doc_id,
                    "chunk_index": chunk["chunk_index"],
                    "payer_name": chunk.get("payer_name", ""),
                    "document_type": chunk.get("document_type", ""),
                    "category": chunk.get("category", ""),
                    "section_type": chunk.get("section_type", ""),
                    "section_title": chunk.get("section_title", ""),
                    "policy_number": chunk.get("policy_number", ""),
                    "icd_codes": chunk.get("icd_codes", []),
                    "cpt_codes": chunk.get("cpt_codes", []),
                    "page_number": chunk.get("page_number", 0),
                    "chunk_type": chunk.get("chunk_type", "full_text"),
                },
            )
        )

    # Upload in batches of 100
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection,
            points=points[i : i + batch_size],
        )

    logger.info(
        "Upserted %d points to Qdrant collection '%s' for doc %s",
        len(points),
        collection,
        doc_id,
    )
    return point_ids


def delete_policy_vectors(doc_id: str) -> None:
    """Delete all Qdrant points for a document from both collections."""
    client = get_qdrant_client()
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    for collection in [settings.qdrant_collection_policies, settings.qdrant_collection_criteria]:
        try:
            client.delete(
                collection_name=collection,
                points_selector=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                ),
            )
            logger.info("Deleted vectors for doc %s from %s", doc_id, collection)
        except Exception as exc:
            logger.warning("Error deleting vectors for %s from %s: %s", doc_id, collection, exc)


def search_policies(
    query_text: str,
    collection: str = None,
    top_k: int = None,
    payer_name: Optional[str] = None,
    cpt_code: Optional[str] = None,
    category: Optional[str] = None,
) -> list[dict]:
    """
    Dense vector search in Qdrant with optional metadata filtering.
    Returns raw results before Cohere reranking.
    """
    collection = collection or settings.qdrant_collection_policies
    top_k = top_k or settings.retrieval_top_k
    embed_model = get_embedding_model()
    client = get_qdrant_client()

    query_vector = embed_model.get_text_embedding(query_text)

    # Build filter
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    conditions = []
    if payer_name:
        conditions.append(FieldCondition(key="payer_name", match=MatchValue(value=payer_name)))
    if cpt_code:
        conditions.append(FieldCondition(key="cpt_codes", match=MatchValue(value=cpt_code)))
    if category:
        conditions.append(FieldCondition(key="category", match=MatchValue(value=category)))

    query_filter = Filter(must=conditions) if conditions else None

    results = client.search(
        collection_name=collection,
        query_vector=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
        score_threshold=0.3,
    )

    return [
        {
            "text": r.payload.get("text", ""),
            "score": r.score,
            "payload": r.payload,
            "point_id": r.id,
        }
        for r in results
    ]
