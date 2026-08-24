# ============================================================
# rag/document_loader.py
# WHAT THIS DOES: Loads documents from disk and splits them
#                 into smaller chunks for the vector database.
# ============================================================
#
# CONCEPT — WHY WE SPLIT DOCUMENTS:
#   Imagine you have a 100-page manual. You can't send all
#   100 pages to GPT every time someone asks a question —
#   it's too expensive and exceeds the context window.
#   Instead, we split the manual into small chunks (like
#   paragraphs), store all chunks in a vector database, and
#   only retrieve the 3-4 most relevant chunks at query time.
#
# ============================================================

import os
from typing import List

# LangChain's text splitter — breaks documents into chunks
from langchain.text_splitter import RecursiveCharacterTextSplitter

# LangChain document type — a standard container for text + metadata
from langchain.schema import Document

# Our central config
from config import CHUNK_SIZE, CHUNK_OVERLAP, DATA_DIR


def load_text_file(file_path: str) -> str:
    """
    Reads a plain text file and returns its content as a string.

    WHY: Simple files don't need fancy loaders. For PDFs you
         would use PyPDFLoader from langchain_community.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_all_documents(data_dir: str = DATA_DIR) -> List[Document]:
    """
    Loads every .txt file from the data folder and returns a
    list of LangChain Document objects.

    WHY Document objects: They carry both the text AND metadata
    (like filename, page number) so we can trace WHERE an
    answer came from. This is critical for auditability.
    """
    documents = []

    # Loop through every file in the data directory
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(data_dir, filename)
            content = load_text_file(file_path)

            # Create a Document object with source metadata
            # The metadata lets us tell the user "this answer
            # came from sample_docs.txt"
            doc = Document(
                page_content=content,
                metadata={"source": filename, "type": "text"}
            )
            documents.append(doc)
            print(f"  Loaded: {filename} ({len(content)} chars)")

    print(f"  Total documents loaded: {len(documents)}")
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits large documents into smaller chunks.

    WHY RecursiveCharacterTextSplitter:
        It tries to split at natural boundaries first:
        paragraph breaks → sentence breaks → word breaks.
        This preserves meaning better than cutting at
        exactly 800 characters regardless of content.

    The overlap (100 chars) means each chunk shares 100
    characters with the next one. This prevents losing
    context when a sentence spans two chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,        # Target size of each chunk
        chunk_overlap=CHUNK_OVERLAP,  # Overlap between chunks
        length_function=len,          # How to measure chunk size
    )

    chunks = splitter.split_documents(documents)
    print(f"  Split into {len(chunks)} chunks")
    return chunks


def load_and_split() -> List[Document]:
    """
    Convenience function: load documents AND split them.
    This is what most of the code calls.
    """
    print("\n[DocumentLoader] Loading documents...")
    docs = load_all_documents()

    print("[DocumentLoader] Splitting into chunks...")
    chunks = split_documents(docs)

    return chunks
