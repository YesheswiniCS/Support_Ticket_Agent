"""Adapt FastEmbed's small local model to LangChain's Embeddings interface."""

from functools import lru_cache

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings

from app.config import get_settings


class LocalEmbeddings(Embeddings):
    """Generate vectors locally without sending document text to an API."""

    def __init__(self, model_name: str):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vectors = self.model.query_embed(text)
        return next(vectors).tolist()


@lru_cache
def get_embeddings() -> LocalEmbeddings:
    return LocalEmbeddings(model_name=get_settings().embedding_model)
