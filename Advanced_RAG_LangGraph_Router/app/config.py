"""Central place for settings loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_provider: str = "ollama"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_base_url: str = "http://host.docker.internal:11434"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = ""
    web_search_provider: str = "tavily"
    tavily_api_key: str = ""
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "student_assistant"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    top_k: int = 20
    rerank_top_k: int = 5
    max_retries: int = 2
    request_timeout_seconds: float = 30.0

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
