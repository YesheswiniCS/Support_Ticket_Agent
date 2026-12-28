# Student Assistant: Advanced RAG with a LangGraph Router

This project answers training-institute questions with a small, explainable RAG workflow. It uses FastAPI, LangGraph, LangChain and Qdrant. The ten Markdown files under `data/` are the current demo knowledge base; the institute files are explicitly sample policies, not official rules.

## What the application does

1. FastAPI validates the question and assigns a conversation `thread_id`.
2. LangGraph asks the configured model for a structured route and a one-line reason. If the model cannot be reached, a small rule-based fallback routes the request.
3. `course_docs` and `policy_docs` search Qdrant with dense plus BM25 hybrid retrieval. `web_search` uses DuckDuckGo and keeps real result titles, snippets and URLs. `direct` answers a greeting or general coding question. `out_of_scope` returns a polite limit message.
4. Document routes retrieve up to 20 candidates, rerank them, keep up to five and grade their relevance.
5. Empty course results get at most two rewritten-query retries, then fall back to web search. Policy results get at most two retries and then return `I don't know.`
6. The model answers from the selected evidence with document/section or URL citations. A structured grounding check can trigger one regeneration. Unsupported results become `I don't know.`
7. LangGraph's in-memory checkpointer keeps conversation messages for the same thread ID while the API process is running. Short follow-ups such as “explain that more simply” use that thread's recent turns to retain the topic and route. If no usable earlier turn exists, the assistant says it does not know.

## Project map

```text
app/
  api/           Pydantic HTTP request and response models
  retrieval/     Markdown loading, chunking, embeddings, Qdrant and reranking
  router/        Structured route, graph state, retrieval retries and verification
  services/      Ollama/optional cloud LLM and DuckDuckGo integrations
data/            Ten course and institute Markdown documents
evaluation/      30 labeled routing prompts and optional live faithfulness run
tests/           Offline automated checks
docs/            Learning notes and graph diagram
scripts/         Document ingestion helper
```

## Environment and data

Copy `.env.example` to `.env`. Ollama is the default and requires no API key; Groq and OpenAI remain optional when their provider is explicitly selected. Do not commit `.env`; the Git and Docker ignore files exclude it. Compose passes the project-root `.env` to the API container. Ingestion does not recreate the Qdrant collection: stable point IDs make repeated ingestion update the same chunks instead of adding duplicates. The checked knowledge base contains ten Markdown files and was last verified to index as 11 chunks.

### Ollama setup (default)

Install Ollama on the host and start its service. Check available models with `ollama list`. The configured lightweight model is `qwen2.5:1.5b`. If it is missing, `ollama pull qwen2.5:1.5b` downloads model data; check disk usage and choose whether to run that command yourself. The app does not download models automatically. The API container connects to `http://host.docker.internal:11434`; Ollama must accept connections from Docker Desktop. Adjust `OLLAMA_MODEL` or `OLLAMA_BASE_URL` in `.env` if needed. Connection attempts fail fast after a short connect timeout; overall model requests keep the configured request timeout. Connection/model availability errors return a safe 503; request timeouts return 504.

### Web search

`WEB_SEARCH_PROVIDER=duckduckgo` selects keyless DuckDuckGo search. Only returned results with real URLs are used as evidence or citations; empty results produce the normal `I don't know.` response. Search timeouts return 504 and other failures return a safe 503. Tavily is not used or verified by this version.

## Run with the existing Docker setup

Docker Desktop must be running. These commands build and start the API while using the Compose Qdrant service on its existing ports:

```powershell
docker compose build api
docker compose up -d api
```

Index the ten Markdown documents. Ingestion is additive/upsert based and does not delete Qdrant points:

```powershell
docker compose run --rm api python -m scripts.ingest
```

Open `http://localhost:8000` for the small chat page, or `http://localhost:8000/docs` for Swagger. `POST /chat` accepts:

```json
{
  "question": "What attendance is required for certification?",
  "thread_id": "demo-student-1"
}
```

Reuse the returned `thread_id` on the next request to continue that conversation. If you leave it out, the API creates a new thread for that request. `POST /ingest` performs the same non-destructive indexing. `GET /health` checks that the API process is responding.

Run offline tests and the route-fallback evaluation without calling any provider:

```powershell
docker compose run --rm --no-deps api python -m pytest -q
docker compose run --rm --no-deps api python -m evaluation.run_routing_evaluation
docker compose run --rm -e RUN_QDRANT_INTEGRATION=1 api python -m pytest -q tests/test_qdrant_integration.py
```

Run the live structured-router evaluation when the configured provider is available. With the default setup, it uses the local Ollama model, disables rule fallback, and records every prediction and failure under `evaluation/`:

```powershell
docker compose run --rm --no-deps api python -m evaluation.run_live_routing_evaluation --live
```

Cloud provider calls may consume quota. A failed request is recorded as a failed case with no prediction; it is never silently replaced by a rule route.

The optional faithfulness evaluation sends requests to the configured LLM and may use DuckDuckGo for web cases. It is not run by default. Compose mounts `evaluation/` so its JSON result is retained on the host:

```powershell
docker compose run --rm api python -m evaluation.run_faithfulness_evaluation --live
```

Confirm the local model is available first. Optional cloud LLM calls may consume quota or incur charges. Results are written to `evaluation/faithfulness_results.json`.

## Routes

| Route | Source and behavior |
| --- | --- |
| `course_docs` | Course Markdown in Qdrant; two query rewrites, then web fallback if no chunks pass grading. |
| `policy_docs` | Institute Markdown in Qdrant; two query rewrites, then `I don't know.` if unsupported. |
| `web_search` | DuckDuckGo current or external results, cited using real returned URLs. No API key required. |
| `direct` | Greetings, thanks, and specific coding-task or debugging help that does not ask for a course concept explanation. |
| `out_of_scope` | Explains the supported topics without making up an answer. |

Route selection uses a LangChain structured-output schema (`RouteDecision`). Exact greetings and common requests to reveal the system prompt use a small deterministic route shortcut, so those cases do not wait on the LLM. Other supported questions use the structured router; the rule fallback remains available when provider access fails. The offline routing score does not measure live structured-model routing.

## Important technology choices

- **LangGraph** makes route selection, retrieval, retries, answer generation and verification named workflow steps. The compiled graph is shown in [architecture.svg](docs/architecture.svg); source is [architecture.mmd](docs/architecture.mmd).
- **LangChain** supplies common `Document`, embedding, vector store and chat model interfaces.
- **Qdrant** stores chunks, metadata and dense/sparse vectors. Hybrid search combines semantic similarity with BM25 keyword matches.
- **FastEmbed** runs compact dense embeddings and the ONNX cross-encoder locally, avoiding a large local LLM or PyTorch dependency.
- **Ollama** is the default local LLM provider, configured for the small `qwen2.5:1.5b` model. Groq and OpenAI-compatible providers remain optional.
- **DuckDuckGo** supplies external result titles, snippets and URLs without an API key. Availability depends on external network access and service behavior.
- **FastAPI and Pydantic** define the HTTP service and validate requests/responses. **TypedDict** describes data shared across LangGraph nodes.

## Ingestion and citations

`document_loader.py` attaches the filename and `course`/`institute` category. `chunking.py` keeps section and chunk metadata. The current Markdown files have no printed page numbers, so citations use the filename and heading section; sources that include page metadata can use page numbers, and web citations use URLs. The files are not modified during indexing.

## Evaluation notes

The routing dataset has 30 questions, six per route. The final live Ollama evaluation scored **28/30 (93.3%)** with fallback and production fast paths disabled; per-question results are in [live_routing_results.json](evaluation/live_routing_results.json). The six-case live answerability/grounding agreement was **6/6**. These measured results and the remaining DuckDuckGo no-results limitation are documented in [evaluation/RESULTS.md](evaluation/RESULTS.md). Offline unit tests cover graph control flow, retry limits, citation construction, structured grading, memory and API response handling.

## Five-minute demo

See the timed, worded presentation plan in [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md). It uses the observed DuckDuckGo no-results response as the failure case.

See [SUBMISSION_READINESS.md](docs/SUBMISSION_READINESS.md) for the requirement-by-requirement audit and [LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) for a file-by-file explanation.
