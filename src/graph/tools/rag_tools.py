import os

from langchain_chroma import Chroma
from langchain_core.tools import tool

from src.config import embeddings

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CHROMA_PATH = os.path.join(BASE_DIR, "data", "chroma_db")
COLLECTION_NAME = "abinbev_docs"

_vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings,
)


@tool
def search_documents(query: str, doc_filter: str = "") -> str:
    """Search AB InBev internal documents using semantic similarity.

    Args:
        query: The search query to embed and match against document chunks.
        doc_filter: Optional document type to restrict search. One of:
                    'annual_report', 'inventory_sop', 'marketing_strategy',
                    'meeting_minutes', 'product_launch'. Leave empty to search all.

    Returns formatted chunks with source citations.
    """
    search_kwargs = {"k": 5}
    if doc_filter:
        search_kwargs["filter"] = {"doc_type": {"$eq": doc_filter}}

    results = _vectorstore.similarity_search(query, **search_kwargs)

    if not results:
        return "No relevant documents found."

    chunks = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        section = doc.metadata.get("section_title", "")
        header = f"[Source: {source} | Section: {section}]" if section else f"[Source: {source}]"
        chunks.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(chunks)
