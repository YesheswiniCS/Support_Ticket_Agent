# Learning guide: explaining the project

## Request path

```text
FastAPI request -> Pydantic validation -> LangGraph route -> selected source
  -> retrieve 20 -> rerank to 5 -> grade -> rewrite/retry if needed
  -> answer with citations -> verify -> optionally regenerate once -> response
```

## Important files

| File | What it does |
| --- | --- |
| `app/main.py` | Serves the chat page and API endpoints, starts a unique thread when needed, calls LangGraph, and maps timeout/service failures to safe HTTP errors. |
| `app/static/index.html` | Small browser chat page that shows the answer, route, route reason, thread ID and cited sources. |
| `app/api/schemas.py` | Pydantic request and response models. The response contains answer, route, one-line reason, search mode, thread ID and cited sources. |
| `app/config.py` | Loads Ollama/Groq/OpenAI selection, model address, web-search provider, Qdrant address and timeout from environment. It never prints `.env`. |
| `app/router/schemas.py` | Pydantic structured outputs for route decisions, chunk grades and grounding checks. |
| `app/router/state.py` | `TypedDict` fields passed between nodes. `add_messages` joins messages across graph calls. |
| `app/router/router.py` | Route selection, local/web retrieval, relevance grading, retries, course fallback, answer generation, grounding verification and graph edges. |
| `app/retrieval/document_loader.py` | Loads Markdown/text files and attaches filename plus `course` or `institute` metadata. |
| `app/retrieval/chunking.py` | Splits documents into overlapping chunks and keeps a heading section locator. |
| `app/retrieval/embeddings.py` | Implements LangChain's embedding interface with local FastEmbed dense vectors. |
| `app/retrieval/vector_store.py` | Creates or connects to Qdrant hybrid storage. Deterministic IDs make repeated ingestion idempotent; no collection deletion is used. |
| `app/retrieval/reranker.py` | Uses a compact FastEmbed ONNX cross-encoder to reorder retrieved text. |
| `app/services/llm.py` | Creates the default local Ollama model or optional Groq/OpenAI-compatible models, with request timeouts and structured output. |
| `app/services/web_search.py` | Calls DuckDuckGo with a timeout and keeps actual result titles, snippets and URLs as evidence/citation metadata. |
| `scripts/ingest.py` | Indexes the current data folder and reports document/chunk counts. |
| `evaluation/routing_questions.jsonl` | 30 labeled prompts: six expected examples for each route. |
| `evaluation/run_routing_evaluation.py` | Measures only the offline rule fallback; no LLM request is sent. |
| `evaluation/run_faithfulness_evaluation.py` | Optional live app evaluation. It exits without calling any provider unless `--live` is supplied. |
| `tests/test_project.py` | Offline unit and API tests with fake model/store responses. |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Build the API image while keeping local secrets out of the Docker build context. Compose retains the named Qdrant volume. |

## Graph node walkthrough

- `classify_question` sends normal questions to the structured router and includes recent turns from the current `thread_id` so short follow-ups keep their topic. Exact greetings and common system-prompt extraction requests take quick deterministic routes without an LLM round trip. If a follow-up has no usable history, it goes out of scope. If provider setup or a normal route request fails, `route_by_rules` chooses a safe fallback. The reason is kept to one line.
- `retrieve_and_rerank` calls Qdrant for up to 20 category-filtered chunks or calls DuckDuckGo for web results, then returns at most five reranked chunks.
- `grade_documents` grades each candidate using a structured model result. If the model is unavailable, a small lexical overlap check is used and tests can run offline.
- `rewrite_query` rephrases the original question without adding facts. `retry_count` limits retries to two.
- `course_to_web` changes the search source after course retrieval and its retries fail. Policy search never falls back to web.
- `generate_answer` passes recent thread messages and evidence to the model. It includes source/section, page or URL citation labels.
- `verify_answer` requests a `GroundingGrade`. An unsupported answer gets one regeneration. If the second check fails, the workflow returns `I don't know.`
- `finish` appends the final assistant response to the thread. The `MemorySaver` checkpointer uses the thread ID to restore earlier messages in the current process.

## Retrieval terms

An **embedding** represents text as numbers. Dense search finds related meanings. **BM25** helps find matching keywords. Qdrant's hybrid retrieval combines these candidate lists. A cross-encoder compares the question and each candidate passage together to improve ordering. A relevance grader removes passages that do not appear useful before generation.

## Citation note

The provided materials are Markdown and do not have printed page numbers. The app cites a filename and section heading for those files. If a future document loader provides `page_number`, citations show that page; web results are cited by URL. The sample institute Markdown is explicitly labeled sample policy and must not be presented as official policy.

## Conversation memory note

Reuse the API response's `thread_id` in the next request. The current graph uses an in-memory checkpointer, so messages survive between requests while this API process runs, but disappear after a restart. This avoids adding another storage service to the internship project.

## Evaluation note

The rule fallback routing evaluation can be repeated without keys or network access. The structured LLM route is not measured by that number. The faithfulness script is opt-in because live runs depend on local Ollama or may consume optional cloud provider quota. No live model or DuckDuckGo calls are made by `pytest`.

## Local model setup

The default `LLM_PROVIDER=ollama` points the API container at the host service using `OLLAMA_BASE_URL=http://host.docker.internal:11434`. The model comes from `OLLAMA_MODEL` (default `qwen2.5:1.5b`). Run `ollama list` to check local models. If it is missing, a user must decide whether to download it; the app never runs a pull command. Ollama must be running and reachable from Docker. The connection timeout is kept short so an offline host does not hold a request for the full generation timeout; other model calls use the configured request timeout.
