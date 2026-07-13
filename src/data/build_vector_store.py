import os
import re

import pymupdf4llm
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import embeddings

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PDF_DIR = os.path.join(BASE_DIR, "static_data", "unstructured_data")
CHROMA_PATH = os.path.join(BASE_DIR, "data", "chroma_db")
COLLECTION_NAME = "abinbev_docs"

DOC_TYPE_MAP = {
    "Annual_Report_2025.pdf": "annual_report",
    "Inventory_SOP_2025.pdf": "inventory_sop",
    "Marketing_Strategy_2025.pdf": "marketing_strategy",
    "Meeting_Minutes_April_2025.pdf": "meeting_minutes",
    "Product_Launch_Note_Budweiser_Magnum_2025.pdf": "product_launch",
}


def extract_markdown(pdf_path: str) -> str:
    return pymupdf4llm.to_markdown(pdf_path)


def split_by_sections(markdown_text: str) -> list[dict]:
    pattern = re.compile(r"^(#{1,3} .+)$", re.MULTILINE)
    positions = [(m.start(), m.group(1)) for m in pattern.finditer(markdown_text)]

    if not positions:
        return [{"title": "Document", "content": markdown_text.strip()}]

    chunks = []
    for i, (start, heading) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(markdown_text)
        content = markdown_text[start:end].strip()
        title = re.sub(r"^#+\s*", "", heading).strip()
        if content:
            chunks.append({"title": title, "content": content})

    return chunks


def create_documents(chunks: list[dict], pdf_file: str) -> list[Document]:
    doc_type = DOC_TYPE_MAP.get(pdf_file, "unknown")
    return [
        Document(
            page_content=chunk["content"],
            metadata={
                "source": pdf_file,
                "doc_type": doc_type,
                "section_title": chunk["title"],
                "chunk_index": i,
            },
        )
        for i, chunk in enumerate(chunks)
    ]


def build_vector_store():
    os.makedirs(CHROMA_PATH, exist_ok=True)

    all_documents = []
    for pdf_file in sorted(os.listdir(PDF_DIR)):
        if not pdf_file.endswith(".pdf"):
            continue

        pdf_path = os.path.join(PDF_DIR, pdf_file)
        print(f"\n[{DOC_TYPE_MAP.get(pdf_file, 'unknown')}] {pdf_file}")

        markdown = extract_markdown(pdf_path)
        chunks = split_by_sections(markdown)
        print(f"  {len(chunks)} sections extracted")

        documents = create_documents(chunks, pdf_file)
        all_documents.extend(documents)
        print(f"  {len(documents)} documents prepared")

    vectorstore = Chroma.from_documents(
        documents=all_documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
    )

    print(f"\nDone. {len(all_documents)} chunks indexed in ChromaDB at: {CHROMA_PATH}")
    print(f"Total in collection: {vectorstore._collection.count()}")


if __name__ == "__main__":
    print(f"PDF source dir : {PDF_DIR}")
    print(f"ChromaDB path  : {CHROMA_PATH}\n")
    build_vector_store()
