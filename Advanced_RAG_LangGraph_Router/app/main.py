"""FastAPI application entry point."""

from uuid import uuid4
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langchain_core.messages import HumanMessage

from app.api.schemas import ChatRequest, ChatResponse, IngestResponse, Source
from app.retrieval.chunking import split_documents
from app.retrieval.document_loader import load_documents
from app.retrieval.vector_store import create_vector_store
from app.router.router import assistant_graph
from app.services.provider_errors import ProviderAuthenticationError, ProviderUnavailableError, WebSearchError

app = FastAPI(title="Student Assistant", version="1.0.0")
CHAT_PAGE = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(CHAT_PAGE.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    thread_id = request.thread_id or str(uuid4())
    try:
        result = assistant_graph.invoke(
            {"question": request.question, "messages": [HumanMessage(content=request.question)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        return ChatResponse(
            answer=result.get("answer", "I don't know."),
            route=result.get("route", "out_of_scope"),
            route_reason=result.get("route_reason", "No route was returned."),
            retrieval_mode=result.get("search_mode", ""),
            thread_id=thread_id,
            sources=[Source(**source) for source in result.get("sources", [])],
        )
    except (TimeoutError, httpx.TimeoutException):
        raise HTTPException(status_code=504, detail="A model, search, or database request timed out. Please retry.")
    except ProviderAuthenticationError as error:
        key_name = f"{error.provider.upper()}_API_KEY"
        raise HTTPException(
            status_code=503,
            detail=f"{error.provider} authentication failed. Check the {key_name} configuration.",
        ) from None
    except ProviderUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    except WebSearchError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    except Exception as error:
        # Do not return provider exception text because it may contain request details.
        raise HTTPException(
            status_code=503,
            detail=f"The assistant service is unavailable ({type(error).__name__}). Check provider settings and Qdrant.",
        ) from error


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    try:
        documents = load_documents()
        if not documents:
            raise ValueError("No Markdown or text files were found under data/.")
        chunks = split_documents(documents)
        create_vector_store(chunks)
        return IngestResponse(message="Knowledge documents indexed.", chunks_indexed=len(chunks))
    except TimeoutError as error:
        raise HTTPException(status_code=504, detail="Qdrant indexing timed out. Please retry.") from error
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Document indexing failed ({type(error).__name__}). Check Qdrant and embedding model setup.",
        ) from error
