"""Create or connect to the Qdrant hybrid vector collection."""

from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode

from app.config import get_settings
from app.retrieval.embeddings import get_embeddings


def create_vector_store(documents: list[Document]) -> QdrantVectorStore:
    """Add or update chunks without deleting any existing Qdrant points."""
    if not documents:
        raise ValueError("There are no document chunks to index.")
    settings = get_settings()
    ids = [
        str(
            uuid5(
                NAMESPACE_URL,
                f"{document.metadata.get('source', '')}:{document.page_content}",
            )
        )
        for document in documents
    ]
    return QdrantVectorStore.from_documents(
        documents,
        embedding=get_embeddings(),
        sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        retrieval_mode=RetrievalMode.HYBRID,
        timeout=settings.request_timeout_seconds,
        ids=ids,
    )


def get_vector_store() -> QdrantVectorStore:
    settings = get_settings()
    return QdrantVectorStore.from_existing_collection(
        embedding=get_embeddings(),
        sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        retrieval_mode=RetrievalMode.HYBRID,
        timeout=settings.request_timeout_seconds,
    )
