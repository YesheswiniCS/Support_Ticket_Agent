"""Search Tavily first, with DuckDuckGo as a no-key fallback."""

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.documents import Document
from tavily import TavilyClient

from app.config import get_settings
from app.services.provider_errors import WebSearchError


def _documents_from_results(results: list[dict], provider: str) -> list[Document]:
    documents = []
    for item in results:
        title = item.get("title") or ""
        url = item.get("url") or item.get("href") or ""
        snippet = item.get("content") or item.get("body") or item.get("snippet") or ""
        if not title or not url or not snippet:
            continue
        documents.append(
            Document(
                page_content=snippet,
                metadata={"source": title, "url": url, "category": "web", "search_provider": provider},
            )
        )
    return documents


def _search_tavily(question: str, api_key: str, timeout: float) -> list[Document]:
    topic = "news" if any(word in question.lower() for word in ("latest", "recent", "today", "news")) else "general"
    try:
        with TavilyClient(api_key=api_key) as client:
            response = client.search(
                question,
                max_results=20,
                search_depth="basic",
                include_answer=False,
                topic=topic,
                timeout=timeout,
            )
        return _documents_from_results(response.get("results", []), "tavily")
    except (TimeoutError, httpx.TimeoutException):
        raise TimeoutError("Tavily search timed out.") from None
    except Exception as error:
        if type(error).__name__ in {"Timeout", "ReadTimeout", "ConnectTimeout"}:
            raise TimeoutError("Tavily search timed out.") from None
        raise WebSearchError(f"Tavily search failed ({type(error).__name__}).") from None


def _search_duckduckgo(question: str, timeout: float) -> list[Document]:
    try:
        with DDGS(timeout=timeout) as search:
            results = search.text(question, max_results=20, backend="duckduckgo")
    except (TimeoutError, httpx.TimeoutException):
        raise TimeoutError("DuckDuckGo search timed out.") from None
    except DDGSException as error:
        # DDGS 9.16 raises this instead of returning [] when a query has no results.
        if str(error).strip() == "No results found.":
            return []
        raise WebSearchError("DuckDuckGo search failed (DDGSException).") from None
    except Exception as error:
        raise WebSearchError(f"DuckDuckGo search failed ({type(error).__name__}).") from None
    return _documents_from_results(results or [], "duckduckgo")


def search_web(question: str) -> list[Document]:
    settings = get_settings()
    provider = settings.web_search_provider.lower()
    if provider == "duckduckgo":
        return _search_duckduckgo(question, settings.request_timeout_seconds)
    if provider != "tavily":
        raise ValueError("WEB_SEARCH_PROVIDER must be 'tavily' or 'duckduckgo'.")

    tavily_error: Exception | None = None
    if settings.tavily_api_key:
        try:
            results = _search_tavily(question, settings.tavily_api_key, settings.request_timeout_seconds)
            if results:
                return results
        except (TimeoutError, WebSearchError) as error:
            tavily_error = error

    try:
        # A configured Tavily provider falls back to DuckDuckGo when keyless, empty, or unavailable.
        return _search_duckduckgo(question, settings.request_timeout_seconds)
    except TimeoutError:
        if tavily_error is not None and isinstance(tavily_error, TimeoutError):
            raise TimeoutError("Tavily and DuckDuckGo searches timed out.") from None
        raise
    except WebSearchError:
        if tavily_error is not None:
            raise WebSearchError("Tavily and DuckDuckGo searches failed.") from None
        raise
