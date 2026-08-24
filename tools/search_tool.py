# ============================================================
# tools/search_tool.py
# WHAT THIS DOES: Wraps the RAG retriever as a LangChain Tool
#                 so the agent can CALL it like a function.
# ============================================================
#
# CONCEPT — WHAT IS A TOOL:
#   An agent doesn't just answer questions from memory.
#   It has TOOLS it can call — like a person who can search
#   Google, open a calculator, or call a colleague.
#
#   Here we create two tools:
#   1. document_search — searches our vector database
#   2. get_current_date — returns today's date (simple example)
#
#   The agent DECIDES which tool to call and WHEN.
#   That decision-making is what makes it "agentic".
#
# ============================================================

from datetime import datetime
from typing import Callable

# Tool decorator — turns a Python function into an agent tool
from langchain.tools import tool

# We'll inject the retriever at runtime
_retriever = None


def set_retriever(retriever):
    """Store the retriever so tools can use it."""
    global _retriever
    _retriever = retriever


# ── Tool 1: Document Search ───────────────────────────────
@tool
def document_search(query: str) -> str:
    """
    Search the company knowledge base for information.
    Use this tool when the user asks about company policies,
    procedures, IT support, expenses, or HR information.

    WHY the docstring matters: The agent reads this docstring
    to decide WHEN to use this tool. A good description =
    the agent uses the tool correctly.
    """
    if _retriever is None:
        return "Error: Vector store not initialized."

    # Retrieve the most relevant document chunks
    docs = _retriever.invoke(query)

    if not docs:
        return "No relevant documents found for this query."

    # Format the retrieved chunks into a readable string
    # The agent will use this text to formulate its answer
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        results.append(f"[Source {i}: {source}]\n{doc.page_content}")

    # Join all chunks with a separator
    formatted = "\n\n---\n\n".join(results)

    print(f"  [Tool:document_search] Retrieved {len(docs)} chunks for: '{query}'")
    return formatted


# ── Tool 2: Current Date ──────────────────────────────────
@tool
def get_current_date(dummy: str = "") -> str:
    """
    Get today's date. Use this when the user asks about
    deadlines, time-sensitive policies, or current date.

    WHY this tool exists: Shows that agents can call ANY
    function as a tool — APIs, databases, web searches,
    calculators, etc. Not just document retrieval.
    """
    today = datetime.now().strftime("%A, %B %d, %Y")
    print(f"  [Tool:get_current_date] Returning: {today}")
    return f"Today's date is: {today}"


# ── Tool 3: Confidence Checker ────────────────────────────
@tool
def check_answer_confidence(answer: str) -> str:
    """
    Check if an answer is specific enough to be useful.
    Returns 'HIGH', 'MEDIUM', or 'LOW' confidence signal.
    Use this before finalizing a response to the user.

    WHY this exists: Demonstrates human-in-the-loop logic.
    Low confidence answers get flagged for human review
    instead of being sent directly to the user.
    """
    # Simple heuristic: short vague answers = low confidence
    word_count = len(answer.split())
    has_specifics = any(char.isdigit() for char in answer)

    if word_count > 30 and has_specifics:
        confidence = "HIGH"
    elif word_count > 15:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    print(f"  [Tool:check_confidence] Answer words={word_count}, confidence={confidence}")
    return confidence


# ── Export all tools ──────────────────────────────────────
def get_all_tools():
    """Return the list of tools available to the agent."""
    return [document_search, get_current_date, check_answer_confidence]
