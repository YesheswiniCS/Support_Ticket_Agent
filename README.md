# Support Ticket Triage & Draft-with-Retry Agent

A small CLI project that uses LangGraph to classify a customer ticket, retrieve local help content, draft and verify a reply, retry when needed, and escalate after a bounded number of attempts. The default workflow runs without an API key.

## Setup

Use Python 3.10 or newer. From the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Optional Groq setup: copy `.env.example` to `.env` and set `GROQ_API_KEY`. Without a key, the app uses deterministic local replies. `GROQ_MODEL` and `MAX_ATTEMPTS` can also be set in `.env`.

## Run

```powershell
python main.py
```

Enter a support ticket and press Enter. Submit an empty ticket to exit. Each run writes the complete final state and audit trail to `outputs/<ticket-id>.json`.

## Tests

```powershell
python -m unittest -v
```

## Workflow

`classify_ticket` assigns a category (`billing`, `bug`, `access`, or `other`) and priority. `retrieve_context` searches `data/knowledge_base.json` within that category. `draft_reply` uses Groq when configured and available, otherwise a deterministic local response. `verify_reply` checks ticket ID, category guidance, tone, and unsupported promises. A failed check sends the graph back to drafting until `MAX_ATTEMPTS`; remaining failures are marked `escalated`.

```mermaid
flowchart TD
    START --> classify_ticket --> retrieve_context --> draft_reply --> verify_reply
    verify_reply -->|Approved| END
    verify_reply -->|Rejected and attempts below limit| draft_reply
    verify_reply -->|Retry limit reached| escalate_ticket --> END
```

The JSON audit log records timestamps, node actions, verification results, and escalation. This starter project stores local ticket output in `outputs/`; avoid putting sensitive customer information into a development environment.
