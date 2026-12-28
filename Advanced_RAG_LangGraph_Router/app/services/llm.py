"""Build a chat model from the configured provider."""

from typing import Any, Sequence

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import get_settings
from app.services.provider_errors import ProviderAuthenticationError, ProviderUnavailableError, is_authentication_error


def get_chat_model() -> BaseChatModel:
    settings = get_settings()
    if settings.llm_provider.lower() == "ollama":
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            client_kwargs={
                "timeout": httpx.Timeout(
                    settings.request_timeout_seconds,
                    connect=min(settings.request_timeout_seconds, 2.0),
                )
            },
        )
    if settings.llm_provider.lower() == "groq":
        if not settings.groq_api_key:
            raise ValueError("Set GROQ_API_KEY in your .env file.")
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
            timeout=settings.request_timeout_seconds,
        )

    if settings.llm_provider.lower() == "openai":
        if not settings.openai_api_key:
            raise ValueError("Set OPENAI_API_KEY in your .env file.")
        options = {
            "model": settings.openai_model,
            "api_key": settings.openai_api_key,
            "temperature": 0,
            "timeout": settings.request_timeout_seconds,
        }
        if settings.openai_base_url:
            options["base_url"] = settings.openai_base_url
        return ChatOpenAI(**options)

    raise ValueError("LLM_PROVIDER must be 'ollama', 'groq', or 'openai'.")


def invoke_chat(
    messages: Sequence[BaseMessage],
    output_schema: type[BaseModel] | None = None,
) -> Any:
    """Call the configured LLM and replace auth exceptions with a safe provider label."""
    settings = get_settings()
    try:
        model = get_chat_model()
        if output_schema is not None:
            if settings.llm_provider.lower() == "ollama":
                model = model.with_structured_output(output_schema, method="json_schema")
            else:
                model = model.with_structured_output(output_schema)
        return model.invoke(list(messages))
    except Exception as error:
        if is_authentication_error(error):
            provider = {"groq": "Groq", "openai": "OpenAI", "ollama": "Ollama"}.get(settings.llm_provider.lower(), "LLM")
            raise ProviderAuthenticationError(provider) from None
        if settings.llm_provider.lower() == "ollama":
            if type(error).__name__ in {"ConnectError", "ConnectionError", "ConnectTimeout"}:
                raise ProviderUnavailableError("Ollama", "Check that Ollama is running and OLLAMA_BASE_URL is reachable.") from None
            status_code = getattr(error, "status_code", None)
            if status_code is None:
                status_code = getattr(getattr(error, "response", None), "status_code", None)
            if status_code == 404:
                raise ProviderUnavailableError("Ollama", "The configured model is unavailable; check OLLAMA_MODEL and the local model list.") from None
        raise
