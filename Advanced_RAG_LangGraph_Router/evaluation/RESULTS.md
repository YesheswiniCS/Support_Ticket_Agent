# Evaluation and verification results

Last updated: 2026-12-28. All results below are from the current Ollama/DuckDuckGo implementation unless explicitly labeled otherwise.

## Live Ollama routing

- Provider/model: `ollama` / `qwen2.5:1.5b`.
- Evaluation mode: structured routing, deterministic fallback disabled, fast-path shortcuts disabled for the evaluation so all 30 predictions came from Ollama.
- Final result: **28/30 (93.3%)**. The 85% target was **met**. All 30 predictions returned; there were no provider failures and no fallbacks. The prior baseline was 23/30; an overly long prompt revision measured 21/30, so it was replaced with a shorter system prompt and compact examples.
- Per-route accuracy:

| Expected route | Correct | Accuracy |
| --- | ---: | ---: |
| `course_docs` | 6/6 | 100.0% |
| `policy_docs` | 6/6 | 100.0% |
| `web_search` | 5/6 | 83.3% |
| `direct` | 5/6 | 83.3% |
| `out_of_scope` | 6/6 | 100.0% |

- The two remaining incorrect predictions were `What happened today in generative AI?` → `out_of_scope` (the model treated it as unrelated rather than current technology) and `Hello!` → `web_search` (the model over-weighted the no-history context). Production retains the no-LLM greeting shortcut; this evaluation deliberately disables that shortcut to measure Ollama on all 30 questions.
- The seven baseline errors (LangGraph node, embeddings/BM25, Qdrant metadata, assignment portal/deadline, recursion, regex, and football results) are corrected in the final measured run.
- The measured per-question records, including the model's one-line reason, are in `live_routing_results.json`. The evaluator explicitly sends every prompt to Ollama and disables deterministic fallback.

## Live faithfulness and answerability check

- Six scenarios ran with the current Ollama provider and existing Qdrant collection. No cases had runtime failures.
- Answerability/grounding agreement: **6/6 (100%)**. Four generated answers passed the graph grounding check; two unanswerable policy questions were refused. This is the evaluation script's binary agreement score, not a human factuality review.
- Case results are in `faithfulness_results.json`:

| Case | Route | Expected answerable | Grounded | Agreement |
| ---: | --- | --- | --- | --- |
| 1 | `policy_docs` | Yes | Yes | Pass |
| 2 | `policy_docs` | Yes | Yes | Pass |
| 3 | `policy_docs` | Yes | Yes | Pass |
| 4 | `policy_docs` | No | Yes | Pass |
| 5 | `course_docs` | Yes | Yes | Pass |
| 6 | `policy_docs` | No | Yes | Pass |

## DuckDuckGo and latest-Python route

- Installed integration: `ddgs` **9.16.1**. Its text API accepts a backend selector, and the installed text engines include `duckduckgo`; the configured backend is supported.
- One minimal query (`Python latest release`, one result maximum) raised `DDGSException: No results found.` No title or URL was returned.
- Compatibility fix: DDGS 9.16 raises that exact no-results condition instead of returning an empty list. The app now converts only that condition to an empty result set. Other DDGS exceptions remain safe service errors.
- The live API request `What changed in Python this year?` returned HTTP **200**, route `web_search`, answer `I don't know.`, and **0 sources**. No external URL was available to cite. This is a truthful no-result outcome, not a verified successful live search.
- `web_search_check.json` records the package, minimal query result, and latest-Python API outcome. DuckDuckGo requires no Tavily key. Tavily was not used or verified.

## API and host connectivity

- Compose reported API and Qdrant as running. The API port mapping is `0.0.0.0:8000->8000` (also published on IPv6).
- After waiting for the API startup readiness check: host `GET /health` returned **200**; browser UI `GET /` returned **200**; host `POST /chat` for the latest-Python question returned **200**.
- Earlier immediate requests during API recreation were intermittently refused. Polling `/health` until ready resolved the check; no Compose port configuration change was needed.
- Ollama checks from inside the API container: `/api/tags` returned HTTP **200**, `qwen2.5:1.5b` was visible, a plain generation succeeded, and structured `RouteDecision` output validated successfully.

## Offline and Qdrant tests

- Final offline suite after the routing prompt update and seven misclassification regression cases: **39 passed, 2 skipped**. The two skips are opt-in Qdrant tests.
- Qdrant integration suite: **2 passed**. It verified the existing 11 indexed chunks (10 source documents), category/source metadata, hybrid retrieval, and local reranking. Qdrant data was preserved.
- The suite emitted the existing compatibility warning: Python qdrant-client 1.15.1 with Qdrant server 1.19.2. The integration tests passed.
- Offline rule-fallback evaluation remains **30/30 (100%)**, six examples per route. It is separate from the measured live Ollama result above and is not used as live accuracy.

## Remaining limitations

- Two live Ollama routing misses remain, despite meeting the 85% target. The 1.5B model can still confuse a greeting with web search and miss that current Generative AI news is technology-related.
- DuckDuckGo returned no results in the tested environment. External source URLs and successful web citations remain unverified. No API key is needed; retry when the search provider returns actual results.
- The API uses in-memory LangGraph conversation memory, so conversations do not survive an API process restart.
- The project knowledge base contains ten Markdown files and the institute documents are sample policies, not official institute rules.
