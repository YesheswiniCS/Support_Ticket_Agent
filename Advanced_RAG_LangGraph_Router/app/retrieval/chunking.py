"""Split long documents into smaller passages for retrieval."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks, start=1):
        headings = [line.lstrip("# ").strip() for line in chunk.page_content.splitlines() if line.startswith("#")]
        chunk.metadata["chunk_index"] = index
        if headings:
            chunk.metadata["section"] = headings[0]
        else:
            chunk.metadata.setdefault("section", "document text")
    return chunks
