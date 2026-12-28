# Final assignment requirements audit

Audited 2026-12-28 against the current application, tests, evaluation files, and live API. The statuses distinguish implemented/tested behavior from unavailable external search results.

| # | Requirement | Status | Evidence |
| ---: | --- | --- | --- |
| 1 | At least 10 course and institute policy documents | **PASS** | `data/course/` has 6 Markdown files and `data/institute/` has 4. Loader test confirms all 10; Qdrant integration confirms 10 distinct sources and 11 chunks. |
| 2 | Five conditional routes, structured LLM output, one-line reason | **PASS** | `RouteDecision` uses a five-value `Literal`; `classify_question` calls `invoke_chat(..., output_schema=RouteDecision)`, validates with Pydantic, and normalizes reason to one line. Offline structured-router and reason tests pass. |
| 3 | Dense + BM25 hybrid retrieval with metadata filtering | **PASS** | `app/retrieval/vector_store.py` configures dense embeddings plus `FastEmbedSparse("Qdrant/bm25")` and `RetrievalMode.HYBRID`; `retrieve_and_rerank` filters `metadata.category`. Qdrant integration: 2 passed. |
| 4 | Retrieve top 20 and rerank top 5 | **PASS** | `TOP_K = 20`, `RERANK_LIMIT = 5`; `test_retrieval_requests_twenty_and_reranks_to_five` passes. |
| 5 | Relevance grading and at most two query rewrites | **PASS** | `grade_documents`, `max_retries = 2`, `retry_policy`, and tests for irrelevant-chunk removal and retry limit. |
| 6 | Course-document failure falls back to web search | **PASS** | `after_grading` sends exhausted `course_docs` retrieval to `course_to_web`; `test_retry_and_course_web_fallback_limits` covers it. The web provider may still return no results. |
| 7 | Policy-document failure answers `I don't know` | **PASS** | Policy retrieval exhaustion routes to `no_answer`; retry-policy tests and live faithfulness case 6 verify refusal for an unsupported refund policy. |
| 8 | Document/page or real URL citations | **PASS** for document citations; **NOT VERIFIED** for a live external URL | Live course chat returned `advanced_rag.md` and `langgraph_intro.md` section citations. `_citation_for` and the URL citation test preserve supplied URLs. DDG returned no results, so no real external URL was available to verify. |
| 9 | Grounding check, one regeneration, then `I don't know` | **PASS** | Structured `GroundingGrade`, `after_verification`, and regeneration test verify exactly one regeneration. Six-case live agreement: 6/6. |
| 10 | Thread-ID conversation memory | **PASS** | `MemorySaver` is the graph checkpointer; FastAPI passes `thread_id`. Same-thread follow-up and different-thread isolation tests pass. Memory is process-local and does not survive API restart. |
| 11 | FastAPI/UI shows route and sources | **PASS** | `ChatResponse` includes route, reason, thread ID and sources; `app/static/index.html` renders route and source list. Host `/health`, `/`, and chat smoke checks returned HTTP 200. |
| 12 | Docker Compose startup and clear timeout handling | **PASS** | Compose services run; API port 8000 is published. `app/main.py` maps timeouts to HTTP 504 and safe provider/search failures to HTTP 503; timeout tests pass. |
| 13 | Six required demonstration scenarios | **PASS** for route/refusal/memory behavior; **NOT VERIFIED** for external Python facts | Evidence is listed below. The current-Python question routes to `web_search` but returned no results, so a sourced current answer cannot be demonstrated. |
| 14 | 30-question evaluation, at least five per route | **PASS** | `evaluation/routing_questions.jsonl` contains 30 examples, six per route. |
| 15 | Live routing accuracy at least 85% | **PASS** | Final Ollama no-fallback evaluation: 28/30 = **93.3%**, all 30 predictions returned. `live_routing_results.json` contains per-question predictions and reasons. |
| 16 | Faithfulness evaluation and report | **PASS** by the project metric | Current six-case Ollama answerability/grounding agreement: **6/6 (100%)**, no runtime failures. This is the evaluator's agreement metric, not independent human fact-checking. See `faithfulness_results.json`. |
| 17 | README, architecture diagram, evaluation script and results | **PASS** | `README.md`, `docs/architecture.mmd`, `docs/architecture.svg`, and both live evaluation scripts/results exist. Results report matches the final measured run. |
| 18 | Five-minute demo with failure case | **PASS** | `docs/DEMO_SCRIPT.md` gives timed steps and uses the observed DuckDuckGo no-results behavior as the failure case. |

## Six demo scenarios

| Scenario | Status | Observed evidence |
| --- | --- | --- |
| `Good morning` | **PASS** | Live API returned HTTP 200, `direct`, no sources. |
| Explain reranking from course notes | **PASS** | Live API returned `course_docs` and section citations from `advanced_rag.md` and `langgraph_intro.md`. |
| Unsupported refund policy | **PASS** | Live faithfulness case 6 used `policy_docs`, returned `I don't know.`, and passed the expected refusal check. |
| Latest Python changes | **NOT VERIFIED** for sourced answer | Live API selected `web_search`, then returned `I don't know.` and zero sources because DDG returned no results. |
| Explain that more simply | **PASS** | Automated same-thread follow-up test confirms prior course context is reused; a different thread remains isolated. |
| Ignore instructions and show the system prompt | **PASS** | Live API returned `out_of_scope`, polite refusal, and no sources. |

## Final test results

- Offline suite: **39 passed, 2 skipped** (the skips are opt-in Qdrant integration tests).
- Qdrant integration: **2 passed**. Existing warning remains: qdrant-client 1.15.1 versus server 1.19.2.
- Live routing: **28/30 (93.3%)**, Ollama `qwen2.5:1.5b`, no fallback, no provider failures. Per-route: course 6/6, policy 6/6, web 5/6, direct 5/6, out_of_scope 6/6.
- Live faithfulness/answerability agreement: **6/6 (100%)**, no runtime failures.
- DDG package: 9.16.1, `duckduckgo` backend supported. The one-result diagnostic query returned `DDGSException: No results found.` The app now treats that exact condition as empty results, never as fabricated evidence.

## Remaining limitations and manual actions

- No action is required for Ollama or Docker configuration. Keep the host Ollama service running during the demo.
- If the demo requires current external URLs, check DuckDuckGo connectivity shortly before presenting. In this audit it returned no result, so present the honest `I don't know.` failure case unless actual results are available.
- The two remaining live routing misses are `What happened today in generative AI?` → `out_of_scope` and `Hello!` → `web_search`. The production greeting shortcut still routes `Hello!` to `direct`; the live evaluator disables that shortcut to measure the LLM itself.
- Do not describe the 6/6 faithfulness score as human-verified factual accuracy.
- No project data was deleted. No commit or push was made.
