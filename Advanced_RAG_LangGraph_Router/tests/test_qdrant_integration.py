"""Opt-in tests against the project Qdrant service and local FastEmbed models."""

import os

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import get_settings
from app.retrieval.reranker import rerank
from app.retrieval.vector_store import get_vector_store


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_QDRANT_INTEGRATION") != "1",
    reason="Set RUN_QDRANT_INTEGRATION=1 to use the running Qdrant service.",
)


def test_ingested_points_have_course_and_policy_metadata() -> None:
    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url, check_compatibility=False)
    info = client.get_collection(settings.qdrant_collection)
    assert info.points_count == 11

    points, _ = client.scroll(
        collection_name=settings.qdrant_collection,
        limit=100,
        with_payload=True,
        with_vectors=False,
    )
    metadata = [point.payload["metadata"] for point in points]
    assert {item["category"] for item in metadata} == {"course", "institute"}
    assert len({item["source"] for item in metadata}) == 10
    assert all(item.get("section") for item in metadata)


def test_real_hybrid_retrieval_and_local_reranker() -> None:
    settings = get_settings()
    store = get_vector_store()
    policy_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.category", match=models.MatchValue(value="institute"))]
    )
    candidates = store.similarity_search("attendance needed for certificate", k=20, filter=policy_filter)
    assert candidates
    assert len(candidates) <= 20
    selected = rerank("attendance needed for certificate", candidates, limit=5)
    assert 1 <= len(selected) <= 5
    assert all(doc.metadata["category"] == "institute" for doc in selected)
