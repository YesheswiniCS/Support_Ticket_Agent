"""Rerank retrieved passages with a small CPU-friendly cross encoder."""

from functools import lru_cache

from langchain_core.documents import Document
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import get_settings


@lru_cache
def _get_model() -> TextCrossEncoder:
    model_name = get_settings().reranker_model
    # Keep compatibility with the earlier .env.example model spelling.
    if model_name.startswith("cross-encoder/"):
        model_name = model_name.replace("cross-encoder/", "Xenova/", 1)
    return TextCrossEncoder(model_name=model_name)


def rerank(question: str, documents: list[Document], limit: int) -> list[Document]:
    if not documents:
        return []
    scores = _get_model().rerank(question, [document.page_content for document in documents])
    ranked = sorted(zip(scores, documents), key=lambda item: float(item[0]), reverse=True)
    return [document for _, document in ranked[:limit]]
