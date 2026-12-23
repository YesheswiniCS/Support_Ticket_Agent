"""Small local JSON knowledge base with category-aware keyword retrieval."""

import json
import re
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "knowledge_base.json"


def retrieve_documents(message: str, category: str, limit: int = 3) -> list[dict[str, str]]:
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    words = set(re.findall(r"[a-z0-9']+", message.lower()))
    category_docs = [doc for doc in records if doc["category"] == category]
    ranked: list[tuple[int, dict[str, str]]] = []
    for doc in category_docs:
        score = sum(1 for keyword in doc["keywords"] if keyword.lower() in words or keyword.lower() in message.lower())
        if score:
            ranked.append((score, doc))
    ranked.sort(key=lambda item: item[0], reverse=True)
    max_results = min(max(limit, 1), 3)
    min_results = min(2, len(category_docs), max_results)
    selected: list[dict[str, str]] = []
    selected_ids: set[str] = set()
    selected_contents: set[str] = set()
    for _, doc in ranked:
        if len(selected) >= max_results:
            break
        if doc["id"] not in selected_ids and doc["content"] not in selected_contents:
            selected.append(doc)
            selected_ids.add(doc["id"])
            selected_contents.add(doc["content"])
    for doc in category_docs:
        if len(selected) >= min_results:
            break
        if doc["id"] not in selected_ids and doc["content"] not in selected_contents:
            selected.append(doc)
            selected_ids.add(doc["id"])
            selected_contents.add(doc["content"])
    return [{"id": d["id"], "content": d["content"]} for d in selected]
