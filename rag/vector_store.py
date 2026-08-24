# ============================================================
# rag/vector_store.py
# WHAT THIS DOES: Converts text chunks into vectors (numbers)
#                 and stores them in ChromaDB for fast search.
# ============================================================
#
# CONCEPT — WHAT IS A VECTOR DATABASE:
#   Every piece of text can be converted into a list of numbers
#   (called an embedding or vector). Similar texts produce
#   similar numbers. So "how many leave days?" and "annual
#   leave entitlement" will have very similar numbers.
#
#   When a user asks a question, we convert the question to
#   numbers too, then find the stored chunks with the most
#   similar numbers. That's how we find relevant documents
#   WITHOUT doing keyword search.
#
#   This is the core of RAG (Retrieval Augmented Generation).
#
# ============================================================

import os
from typing import List

# ChromaDB — local vector database (no server needed)
import chromadb
from langchain_community.vectorstores import Chroma

# OpenAI's embedding model — paid, 1536 dimensions
from langchain_openai import OpenAIEmbeddings

# HuggingFace embedding model — FREE, 384 dimensions, runs locally
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain.schema import Document
from config import EMBEDDING_MODEL, EMBEDDING_PROVIDER, VECTOR_DB_DIR, TOP_K_RETRIEVAL


def get_embeddings():
    """
    Returns the embedding model based on config.

    OPENAI  → text-embedding-3-small → 1536 dimensions → costs money
    LOCAL   → all-MiniLM-L6-v2      → 384 dimensions  → completely free

    The 384-dimension model you may have seen is all-MiniLM-L6-v2.
    It runs on your laptop using sentence-transformers library.
    Quality is slightly lower than OpenAI but good enough for most RAG tasks.
    Many production systems actually use local embeddings to save cost.

    To use the free model:
      1. pip install sentence-transformers
      2. Set EMBEDDING_PROVIDER = "local" in config.py
      3. Set EMBEDDING_MODEL = "all-MiniLM-L6-v2" in config.py
      4. Delete data/vectordb/ folder and re-run main.py
    """
    if EMBEDDING_PROVIDER == "local":
        print(f"  Using LOCAL embedding model: {EMBEDDING_MODEL} (FREE, 384 dims)")
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},   # use "cuda" if you have a GPU
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        print(f"  Using OpenAI embedding model: {EMBEDDING_MODEL} (Paid, 1536 dims)")
        return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def build_vector_store(chunks: List[Document]) -> Chroma:
    """
    Takes text chunks, converts them all to vectors, and
    stores everything in ChromaDB on disk.

    WHY persist_directory: So we don't re-embed everything
    every time the app starts. Embedding costs money.
    We build it once, save it, and reuse it.
    """
    print("\n[VectorStore] Building vector store...")
    print(f"  Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")

    # Create the embedding model
    embeddings = get_embeddings()

    # This single call does three things:
    # 1. Calls OpenAI to get vectors for every chunk
    # 2. Stores text + vectors + metadata in ChromaDB
    # 3. Saves everything to disk at VECTOR_DB_DIR
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR,
        collection_name="smartdocagent"
    )

    print(f"  Vector store saved to: {VECTOR_DB_DIR}")
    return vector_store


def load_vector_store() -> Chroma:
    """
    Loads an existing vector store from disk.
    Call this instead of build_vector_store() if the DB
    already exists (much faster — no API calls needed).
    """
    print("\n[VectorStore] Loading existing vector store...")
    embeddings = get_embeddings()

    vector_store = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings,
        collection_name="smartdocagent"
    )
    print("  Vector store loaded.")
    return vector_store


def get_retriever(vector_store: Chroma):
    """
    Creates a retriever from the vector store.

    A retriever is an object with one method: .invoke(query)
    It takes a question and returns the top-k most relevant chunks.

    search_type="mmr" = Maximum Marginal Relevance
    WHY MMR: Instead of returning the 4 most similar chunks
    (which might all say the same thing), MMR balances
    relevance AND diversity. Better answers.
    """
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": TOP_K_RETRIEVAL,       # Return top 4 chunks
            "fetch_k": 20,              # Consider top 20 before MMR filtering
        }
    )
    print(f"  Retriever ready (top-{TOP_K_RETRIEVAL} with MMR)")
    return retriever


def vector_store_exists() -> bool:
    """Check if we already built the vector store."""
    return os.path.exists(VECTOR_DB_DIR) and len(os.listdir(VECTOR_DB_DIR)) > 0
