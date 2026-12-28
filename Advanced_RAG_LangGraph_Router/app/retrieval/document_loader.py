"""Load the plain-text and Markdown knowledge files from data/."""

from pathlib import Path

from langchain_core.documents import Document


def load_documents(data_dir: str = "data") -> list[Document]:
    documents: list[Document] = []
    for path in sorted(Path(data_dir).rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                category = path.parent.name
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "category": category},
                    )
                )
    return documents
