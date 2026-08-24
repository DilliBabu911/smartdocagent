# ============================================================
# main.py — THE ENTRY POINT
# Run this file to start everything.
# ============================================================
#
# HOW TO RUN:
#   1. Copy .env.example to .env and add your OpenAI key
#   2. pip install -r requirements.txt
#   3. python main.py
#
# WHAT HAPPENS WHEN YOU RUN THIS:
#   1. Load documents from data/ folder
#   2. Split them into chunks
#   3. Convert chunks to vectors and store in ChromaDB
#   4. Build the LangGraph agent workflow
#   5. Run a quick test question
#   6. Run evaluation on golden dataset
#   7. Start the FastAPI server
#
# ============================================================

import os
import uvicorn

# RAG pipeline
from rag.document_loader import load_and_split
from rag.vector_store import (
    build_vector_store, load_vector_store,
    get_retriever, vector_store_exists
)

# Agent
from agents.agent_graph import build_agent_graph, run_agent

# Tools (inject retriever)
from tools.search_tool import set_retriever

# Evaluation
from evaluation.evaluator import run_evaluation

# API
from api.server import app, initialize_api

# Config
from config import API_HOST, API_PORT


def main():
    print("\n" + "="*60)
    print("  SMARTDOCAGENT — Agentic RAG System")
    print("  All concepts needed for GenAI/Agentic AI jobs")
    print("="*60)

    # ── STEP 1: Build or load the vector store ────────────
    print("\n[STEP 1] Setting up RAG pipeline...")

    if vector_store_exists():
        # Already built — load from disk (fast, no API cost)
        print("  Vector store found on disk — loading...")
        vector_store = load_vector_store()
    else:
        # First time — build from documents
        print("  Building vector store for the first time...")
        chunks = load_and_split()
        vector_store = build_vector_store(chunks)

    # ── STEP 2: Create retriever and inject into tools ────
    retriever = get_retriever(vector_store)
    set_retriever(retriever)   # Tools can now search the DB
    print("  RAG pipeline ready.")

    # ── STEP 3: Build the agent graph ─────────────────────
    print("\n[STEP 2] Building agent workflow graph...")
    agent_graph = build_agent_graph()

    # ── STEP 4: Run a test question ───────────────────────
    print("\n[STEP 3] Running test question...")
    test_result = run_agent(
        "How many days of annual leave do I get and how far in advance must I apply?",
        agent_graph
    )

    # ── STEP 5: Run evaluation ────────────────────────────
    print("\n[STEP 4] Running evaluation on golden dataset...")
    eval_results = run_evaluation(run_agent, agent_graph)

    print(f"\nEvaluation complete. Pass rate: {eval_results['pass_rate']:.0%}")

    # ── STEP 6: Start API server ──────────────────────────
    print("\n[STEP 5] Starting FastAPI server...")
    print(f"  REST API:   http://localhost:{API_PORT}/ask")
    print(f"  WebSocket:  ws://localhost:{API_PORT}/ws/ask")
    print(f"  API Docs:   http://localhost:{API_PORT}/docs")
    print(f"  Health:     http://localhost:{API_PORT}/health")

    # Inject the agent into the API
    initialize_api(agent_graph, run_agent)

    # Start the server
    # reload=False in production, reload=True during development
    uvicorn.run(app, host=API_HOST, port=API_PORT, reload=False)


if __name__ == "__main__":
    main()
