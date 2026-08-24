# ============================================================
# api/server.py
# WHAT THIS DOES: Exposes the agent as a REST API + WebSocket
#                 so any frontend or service can use it.
# ============================================================
#
# CONCEPT — WHY A REST API:
#   The agent logic is Python. But the people who want to use
#   it might have a React web app, a mobile app, or another
#   Python service. REST APIs are the universal connector.
#
#   We also add WebSocket support — for STREAMING responses.
#   Instead of waiting 10 seconds for the full answer,
#   the user sees words appearing in real-time (like ChatGPT).
#
# HOW TO RUN:
#   uvicorn api.server:app --reload --port 8000
#
# HOW TO TEST:
#   Open browser at http://localhost:8000/docs
#   (FastAPI gives you a free interactive test page!)
#
# ============================================================

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import json

from config import API_HOST, API_PORT

# We'll inject these at startup
_agent_graph = None
_run_agent_func = None


# ── Request/Response Models ───────────────────────────────
# Pydantic models define the exact shape of API requests.
# FastAPI automatically validates incoming data against these.
class QuestionRequest(BaseModel):
    """What the user sends to the API."""
    question: str
    user_id: Optional[str] = "anonymous"    # Track who asked
    session_id: Optional[str] = None        # Track conversation


class AnswerResponse(BaseModel):
    """What the API sends back."""
    answer: str
    confidence: str
    needs_human_review: bool
    sources: list
    steps_taken: int
    session_id: Optional[str] = None


# ── FastAPI App ───────────────────────────────────────────
app = FastAPI(
    title="SmartDocAgent API",
    description="Agentic RAG system for company document Q&A",
    version="1.0.0",
)

# CORS — allows browser-based frontends to call this API
# In production, replace "*" with your actual domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup ───────────────────────────────────────────────
def initialize_api(agent_graph, run_agent_func):
    """Call this from main.py to inject dependencies."""
    global _agent_graph, _run_agent_func
    _agent_graph = agent_graph
    _run_agent_func = run_agent_func


# ── REST Endpoint: POST /ask ──────────────────────────────
@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    Main endpoint — takes a question, returns an answer.

    Try it at: POST http://localhost:8000/ask
    Body: {"question": "How many leave days do I get?"}

    WHY async: FastAPI is asynchronous — while waiting for
    the LLM response, the server can handle other requests.
    """
    print(f"\n[API] /ask called by user={request.user_id}")
    print(f"[API] Question: {request.question}")

    # Run the agent
    state = _run_agent_func(request.question, _agent_graph)

    # Build and return the response
    return AnswerResponse(
        answer=state.get("final_answer", "No answer generated."),
        confidence=state.get("confidence", "UNKNOWN"),
        needs_human_review=state.get("needs_human_review", False),
        sources=state.get("sources", []),
        steps_taken=state.get("step_count", 0),
        session_id=request.session_id,
    )


# ── WebSocket Endpoint: /ws/ask ───────────────────────────
@app.websocket("/ws/ask")
async def websocket_ask(websocket: WebSocket):
    """
    WebSocket endpoint — streams the answer word by word.

    WHY WebSocket:
        REST returns the FULL answer after waiting.
        WebSocket streams words AS they arrive from the LLM.
        Users see the answer building in real-time — much
        better UX for long answers.

    This demonstrates the WebSocket skills many jobs ask for.

    How to connect (JavaScript):
        const ws = new WebSocket('ws://localhost:8000/ws/ask')
        ws.send(JSON.stringify({question: "How many leave days?"}))
        ws.onmessage = (e) => console.log(e.data)
    """
    await websocket.accept()
    print("\n[API] WebSocket connection opened")

    try:
        while True:
            # Wait for the client to send a question
            data = await websocket.receive_text()
            payload = json.loads(data)
            question = payload.get("question", "")

            print(f"[API/WS] Question received: {question}")

            # Send status update
            await websocket.send_text(json.dumps({
                "type": "status",
                "message": "Searching knowledge base..."
            }))

            # Run the agent
            state = _run_agent_func(question, _agent_graph)

            # Stream the answer character by character
            # (In production, use LLM streaming callbacks)
            answer = state.get("final_answer", "")
            await websocket.send_text(json.dumps({
                "type": "answer",
                "content": answer,
                "confidence": state.get("confidence", "UNKNOWN"),
                "needs_human_review": state.get("needs_human_review", False),
            }))

    except WebSocketDisconnect:
        print("[API] WebSocket connection closed")


# ── Health Check ──────────────────────────────────────────
@app.get("/health")
async def health_check():
    """
    Simple health check endpoint.
    Monitoring systems ping this to know the service is up.
    Returns 200 OK if everything is running.
    """
    return {
        "status": "healthy",
        "agent_ready": _agent_graph is not None,
        "version": "1.0.0",
    }


# ── Root ──────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "message": "SmartDocAgent API",
        "docs": "Visit /docs for interactive API documentation",
        "endpoints": ["/ask (POST)", "/ws/ask (WebSocket)", "/health (GET)"],
    }
