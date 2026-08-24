# ============================================================
# config.py — Central configuration for the whole project
# ============================================================
# WHY THIS FILE EXISTS:
#   Instead of hardcoding values like model names or folder
#   paths everywhere, we put them all here. If you want to
#   change the model from gpt-4o to gpt-3.5-turbo, you change
#   it in ONE place and it updates everywhere.
# ============================================================

import os
from dotenv import load_dotenv

# Load .env file so all os.getenv() calls work
load_dotenv()

# ── LLM Settings ──────────────────────────────────────────
# The main model for answering questions
LLM_MODEL = "gpt-4o"

# The model for generating embeddings (numbers that represent text meaning)
#
# OPTION A — OpenAI (paid, needs API key, 1536 dimensions, high quality)
# EMBEDDING_MODEL = "text-embedding-3-small"
#
# OPTION B — Free local model (no API key, 384 dimensions, runs on your laptop)
# Uses HuggingFace sentence-transformers — install with:
# pip install sentence-transformers
# EMBEDDING_MODEL = "all-MiniLM-L6-v2"      # 384 dims — fastest, most popular
# EMBEDDING_MODEL = "all-mpnet-base-v2"      # 768 dims — better quality
# EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5" # 384 dims — excellent for RAG
#
# Active choice:
EMBEDDING_MODEL = "text-embedding-3-small"   # swap to free model if no API key

# Set this to "openai" or "local" to switch embedding provider
EMBEDDING_PROVIDER = "openai"  # "openai" or "local"

# Temperature = how creative the model is
# 0.0 = very consistent/factual  |  1.0 = very creative
LLM_TEMPERATURE = 0.0

# ── RAG Settings ──────────────────────────────────────────
# How many characters per chunk when we split documents
CHUNK_SIZE = 800

# How many characters overlap between chunks
# (so we don't lose context at chunk boundaries)
CHUNK_OVERLAP = 100

# How many chunks to retrieve when answering a question
TOP_K_RETRIEVAL = 4

# ── Paths ─────────────────────────────────────────────────
# Where sample documents live
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Where the vector database stores its files on disk
VECTOR_DB_DIR = os.path.join(os.path.dirname(__file__), "data", "vectordb")

# ── Agent Settings ────────────────────────────────────────
# Maximum number of steps the agent can take before stopping
# (prevents infinite loops)
MAX_AGENT_STEPS = 10

# Confidence threshold — below this, escalate to human review
CONFIDENCE_THRESHOLD = 0.75

# ── API Settings ──────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Keys (loaded from .env) ───────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
