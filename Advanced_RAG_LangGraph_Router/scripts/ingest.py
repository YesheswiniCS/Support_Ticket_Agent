"""Index the files in data/ into the configured Qdrant collection."""

from app.retrieval.chunking import split_documents
from app.retrieval.document_loader import load_documents
from app.retrieval.vector_store import create_vector_store


def main() -> None:
    documents = load_documents()
    if not documents:
        raise SystemExit("No .md or .txt files found under data/.")
    chunks = split_documents(documents)
    create_vector_store(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(documents)} documents.")


if __name__ == "__main__":
    main()
