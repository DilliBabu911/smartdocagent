# ============================================================
# agents/state.py
# WHAT THIS DOES: Defines what information the agent remembers
#                 between each step of its reasoning.
# ============================================================
#
# CONCEPT — WHAT IS STATE IN AN AGENT:
#   When an agent takes multiple steps to answer a question,
#   it needs to remember what happened in previous steps.
#   The "state" is like the agent's working memory.
#
#   In LangGraph, every node (step) receives the current
#   state, does something, and returns an updated state.
#   The state flows through the whole graph.
#
#   Think of it like a baton in a relay race — each runner
#   (agent step) receives the baton, adds to it, and passes
#   it to the next runner.
#
# ============================================================

from typing import TypedDict, List, Annotated
import operator

# BaseMessage is the type for chat messages (human/AI/tool)
from langchain.schema import BaseMessage


class AgentState(TypedDict):
    """
    The complete state of our agent at any point in time.
    LangGraph reads and writes this dict at every step.

    Annotated[List, operator.add] means:
        When multiple steps add messages, they get APPENDED
        to the list rather than overwriting it.
        This keeps the full conversation history intact.
    """

    # The full conversation history
    # Each item is a HumanMessage, AIMessage, or ToolMessage
    messages: Annotated[List[BaseMessage], operator.add]

    # The original question the user asked
    # We keep this so any agent step can reference it
    original_question: str

    # Which step we're on (for debugging and loop prevention)
    step_count: int

    # The final answer (filled in by the last step)
    final_answer: str

    # Confidence level — "HIGH", "MEDIUM", or "LOW"
    # Used to decide whether to escalate to human review
    confidence: str

    # Whether this response needs human review
    # True = the agent wasn't confident enough to answer alone
    needs_human_review: bool

    # Sources used to generate the answer (for auditability)
    sources: List[str]
