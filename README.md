# SmartDocAgent — Production Agentic RAG System

A fully production-patterned agentic AI system built with LangGraph, demonstrating every component required to ship LLM-powered agents into real enterprise environments — not notebook code, not demos.

## Architecture

```
User Question
     │
     ▼
[FastAPI / WebSocket]
     │
     ▼
┌─────────────────────────────────────────┐
│           LangGraph State Graph          │
│                                          │
│  START → retrieve → reason →            │
│          check_confidence →             │
│          ┌── HIGH/MED ──→ respond → END │
│          └── LOW ────────→ escalate→END │
└─────────────────────────────────────────┘
     │
     ▼
[ChromaDB Vector Store — MMR Retrieval]
     │
     ▼
[Evaluation — Faithfulness + Relevance Scoring]
```

## What This Covers

| Component | File | Pattern |
|---|---|---|
| LangGraph multi-agent orchestration | `agents/agent_graph.py` | ReAct, plan-and-execute, state graph |
| Agent state management | `agents/state.py` | Typed state, message accumulation |
| RAG pipeline | `rag/document_loader.py` | Chunking, metadata, versioned index |
| Vector store | `rag/vector_store.py` | ChromaDB, MMR retrieval, dual embedding |
| Tool use / function calling | `tools/search_tool.py` | LangChain @tool, dynamic dispatch |
| Human-in-the-loop | `agents/agent_graph.py` | Confidence gate, escalation path |
| Evaluation framework | `evaluation/evaluator.py` | Golden dataset, faithfulness, relevance |
| Production API | `api/server.py` | FastAPI, async REST, WebSocket streaming |
| Observability config | `config.py` | LangSmith, model versioning |

## Key Design Decisions

**Why LangGraph over a simple chain**
Control flow is explicit code — state transitions are defined, testable, and debuggable. The agent cannot silently skip steps or loop infinitely. This is how you build agents you can actually put in production.

**Why MMR retrieval**
Maximum Marginal Relevance balances similarity *and* diversity. Returning the 4 most similar chunks often means returning the same chunk 4 times. MMR prevents that and produces better, more complete answers.

**Dual embedding support**
Switch between OpenAI `text-embedding-3-small` (1536-dim, paid) and HuggingFace `all-MiniLM-L6-v2` (384-dim, free, runs locally) with one config line. Production cost optimization pattern — local embeddings are good enough for most RAG tasks.

**Evaluation before you ship**
Most agent demos skip this entirely. This project has a golden dataset evaluator that scores faithfulness (hallucination detection) and answer relevance before every promotion. You can't improve what you don't measure.

**Human-in-the-loop as a structural component**
Low-confidence outputs don't silently fail — they route to an escalation node and surface for human review. This is the pattern that separates production AI from demos.

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/dillibabu-devineni/smartdocagent.git
cd smartdocagent
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Add your OpenAI API key to .env

# 3. Run
python main.py

# API available at:
# REST:      http://localhost:8000/ask
# WebSocket: ws://localhost:8000/ws/ask
# Docs:      http://localhost:8000/docs
# Health:    http://localhost:8000/health
```

**To use free local embeddings (no API key needed for embedding):**
```python
# In config.py:
EMBEDDING_PROVIDER = "local"
EMBEDDING_MODEL    = "all-MiniLM-L6-v2"
```

## API Usage

**REST — POST /ask**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get?", "user_id": "user_123"}'
```

Response:
```json
{
  "answer": "Employees receive 15 days of paid annual leave per year...",
  "confidence": "HIGH",
  "needs_human_review": false,
  "sources": ["sample_docs.txt"],
  "steps_taken": 3
}
```

**WebSocket — /ws/ask**
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/ask');
ws.send(JSON.stringify({ question: "How do I reset my password?" }));
ws.onmessage = (e) => console.log(JSON.parse(e.data));
```

## Evaluation

Runs a golden dataset of 4 test cases measuring:
- **Faithfulness** — did the agent answer from the documents or hallucinate?
- **Answer Relevance** — did the answer actually address the question?
- **Pass Rate** — both scores ≥ 0.5 to pass

```
EVALUATION SUMMARY
  Pass Rate:        100% (4/4)
  Avg Faithfulness: 0.82
  Avg Relevance:    0.91
```

## Tech Stack

- **LangGraph** — multi-agent orchestration and state graph
- **LangChain** — tool use, document loaders, LLM abstraction
- **OpenAI GPT-4o** — reasoning and generation
- **ChromaDB** — local vector database with MMR retrieval
- **FastAPI + uvicorn** — async REST and WebSocket API
- **Pydantic** — typed request/response validation
- **LangSmith** — trace-level observability (configure in .env)
- **sentence-transformers** — free local embedding option
- **RAGAS** — production evaluation metrics (faithfulness, relevance)

## Project Structure

```
smartdocagent/
├── main.py                  ← Entry point — wires everything together
├── config.py                ← All settings in one place
├── requirements.txt
├── .env.example
├── data/
│   └── sample_docs.txt      ← Knowledge base (swap in your own docs)
├── rag/
│   ├── document_loader.py   ← Load, chunk, and tag documents
│   └── vector_store.py      ← ChromaDB + MMR + dual embedding support
├── tools/
│   └── search_tool.py       ← LangChain tools: search, date, confidence
├── agents/
│   ├── state.py             ← Typed agent state (TypedDict)
│   └── agent_graph.py       ← Full LangGraph workflow
├── evaluation/
│   └── evaluator.py         ← Golden dataset, faithfulness, relevance
└── api/
    └── server.py            ← FastAPI REST + WebSocket + health check
```

---

Built by [Dilli Babu Devineni](https://linkedin.com/in/dillibabu-devineni) — Agentic AI Engineer
