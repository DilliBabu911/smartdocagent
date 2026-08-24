# ============================================================
# agents/agent_graph.py
# WHAT THIS DOES: Builds the multi-agent workflow using
#                 LangGraph — the core of the whole project.
# ============================================================
#
# CONCEPT — WHAT IS LANGGRAPH:
#   LangGraph lets you build AI workflows as a GRAPH.
#   Each node in the graph is a function (an agent step).
#   Edges connect nodes and control the flow.
#   Conditional edges let the agent DECIDE which path to take.
#
#   Our graph has 4 nodes:
#   1. retrieve    → Search the vector database (RAG)
#   2. reason      → Think about the retrieved docs + question
#   3. check       → Is the answer good enough?
#   4. respond     → Format the final answer for the user
#
#   Flow:
#   START → retrieve → reason → check → (if HIGH/MEDIUM) → respond → END
#                                      → (if LOW) → human_review → END
#
# ============================================================

from typing import Literal

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END

from agents.state import AgentState
from tools.search_tool import document_search, get_current_date, check_answer_confidence, get_all_tools
from config import LLM_MODEL, LLM_TEMPERATURE, MAX_AGENT_STEPS, CONFIDENCE_THRESHOLD


# ── Create the LLM ────────────────────────────────────────
# This is the "brain" — GPT-4 with tools attached
llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
)

# Bind tools to the LLM so it knows it CAN call them
# The LLM will decide on its own when to use which tool
llm_with_tools = llm.bind_tools(get_all_tools())


# ══════════════════════════════════════════════════════════
# NODE 1: retrieve
# PURPOSE: Use the document_search tool to find relevant info
# ══════════════════════════════════════════════════════════
def retrieve_node(state: AgentState) -> AgentState:
    """
    First step: Search the knowledge base.

    WHY a separate retrieve step:
        We want to explicitly control retrieval rather than
        letting the LLM decide whether to retrieve. For
        document Q&A, we ALWAYS want to retrieve first.
        This is the "RAG" part of agentic RAG.
    """
    print(f"\n[Node: retrieve] Searching for: '{state['original_question']}'")

    # Call the document_search tool directly
    # (not through the LLM — we're forcing this step)
    search_results = document_search.invoke(state["original_question"])

    # Create a message saying "I searched and found this"
    tool_message = HumanMessage(
        content=f"Search results:\n\n{search_results}",
        name="document_search"
    )

    return {
        "messages": [tool_message],
        "step_count": state.get("step_count", 0) + 1,
        "sources": ["sample_docs.txt"],  # Track which source was used
    }


# ══════════════════════════════════════════════════════════
# NODE 2: reason
# PURPOSE: LLM reads the retrieved docs and thinks
# ══════════════════════════════════════════════════════════
def reason_node(state: AgentState) -> AgentState:
    """
    Second step: The LLM reads context and generates an answer.

    WHY Chain-of-Thought prompting:
        We tell the LLM to "think step by step" before
        answering. This dramatically improves accuracy
        on complex multi-part questions.
        This is the ReAct pattern — Reason then Act.
    """
    print(f"\n[Node: reason] LLM reasoning over retrieved context...")

    # System prompt — tells the LLM HOW to behave
    system_prompt = SystemMessage(content="""
You are a helpful company assistant that answers questions
based ONLY on the provided company documents.

INSTRUCTIONS:
1. Think step by step before answering (Chain-of-Thought)
2. Only use information from the search results provided
3. If the answer is not in the documents, say so clearly
4. Be specific — include numbers, days, amounts when available
5. Keep answers concise but complete

IMPORTANT: Do not make up information not in the documents.
""")

    # Build the full message history for the LLM
    # [system_prompt] + [all previous messages in state]
    messages = [system_prompt] + state["messages"]

    # Call the LLM — it reads all messages and generates a response
    response = llm_with_tools.invoke(messages)

    print(f"  LLM response: {response.content[:100]}...")

    return {
        "messages": [response],
        "step_count": state["step_count"] + 1,
        "final_answer": response.content,
    }


# ══════════════════════════════════════════════════════════
# NODE 3: check_confidence
# PURPOSE: Evaluate if the answer is good enough
# ══════════════════════════════════════════════════════════
def check_confidence_node(state: AgentState) -> AgentState:
    """
    Third step: Check answer quality.

    WHY this matters:
        This is the human-in-the-loop gate. If the agent
        produced a vague or incomplete answer, we flag it
        for human review instead of sending it to the user.
        This is what separates production AI from demos.
    """
    print(f"\n[Node: check_confidence] Evaluating answer quality...")

    answer = state.get("final_answer", "")

    # Use our confidence tool to evaluate the answer
    confidence = check_answer_confidence.invoke(answer)

    # Decide whether human review is needed
    needs_review = (confidence == "LOW")

    print(f"  Confidence: {confidence} | Needs review: {needs_review}")

    return {
        "confidence": confidence,
        "needs_human_review": needs_review,
        "step_count": state["step_count"] + 1,
    }


# ══════════════════════════════════════════════════════════
# NODE 4a: respond
# PURPOSE: Format the final answer for the user
# ══════════════════════════════════════════════════════════
def respond_node(state: AgentState) -> AgentState:
    """
    Final step (happy path): Deliver the answer.
    """
    print(f"\n[Node: respond] Preparing final response...")

    answer = state.get("final_answer", "I could not find an answer.")
    sources = state.get("sources", [])
    confidence = state.get("confidence", "UNKNOWN")

    # Format the response with sources (auditability)
    formatted = f"{answer}\n\n[Confidence: {confidence} | Sources: {', '.join(sources)}]"

    return {
        "final_answer": formatted,
        "messages": [AIMessage(content=formatted)],
    }


# ══════════════════════════════════════════════════════════
# NODE 4b: human_review
# PURPOSE: Flag low-confidence answers for human review
# ══════════════════════════════════════════════════════════
def human_review_node(state: AgentState) -> AgentState:
    """
    Alternative final step: Escalate to human review.

    In a real system this would:
    - Send a Slack message to the support team
    - Create a ticket in the helpdesk system
    - Email the question to a human reviewer

    For this learning project, we just flag it clearly.
    """
    print(f"\n[Node: human_review] Low confidence — escalating to human review")

    answer = state.get("final_answer", "")
    escalation_message = (
        f"⚠️ This question has been flagged for human review "
        f"(confidence: {state.get('confidence', 'LOW')}).\n\n"
        f"Best available answer: {answer}\n\n"
        f"A human agent will follow up with a verified response."
    )

    return {
        "final_answer": escalation_message,
        "messages": [AIMessage(content=escalation_message)],
        "needs_human_review": True,
    }


# ══════════════════════════════════════════════════════════
# CONDITIONAL EDGE: Should we respond or escalate?
# ══════════════════════════════════════════════════════════
def route_after_confidence_check(
    state: AgentState,
) -> Literal["respond", "human_review"]:
    """
    This is a conditional edge in the graph.
    It looks at the confidence level and decides which
    node to go to next.

    WHY conditional edges:
        This is the "planning" and "decision-making" part
        of an agent. The agent doesn't just execute a
        fixed sequence — it DECIDES based on what it knows.
    """
    if state.get("needs_human_review", False):
        print("  Routing to: human_review")
        return "human_review"
    else:
        print("  Routing to: respond")
        return "respond"


# ══════════════════════════════════════════════════════════
# BUILD THE GRAPH
# ══════════════════════════════════════════════════════════
def build_agent_graph() -> StateGraph:
    """
    Assembles all nodes and edges into the final workflow graph.

    The graph looks like this:
    START
      ↓
    [retrieve]  ← RAG: search vector database
      ↓
    [reason]    ← LLM: think and generate answer
      ↓
    [check_confidence]  ← Evaluate answer quality
      ↓
    (decision)──HIGH/MED──→ [respond] → END
               └──LOW──────→ [human_review] → END
    """
    print("\n[AgentGraph] Building workflow graph...")

    # Create the graph with our AgentState as the data container
    graph = StateGraph(AgentState)

    # Add all nodes (steps) to the graph
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("reason", reason_node)
    graph.add_node("check_confidence", check_confidence_node)
    graph.add_node("respond", respond_node)
    graph.add_node("human_review", human_review_node)

    # Add edges (the arrows connecting steps)
    # These are FIXED edges — always go in this direction
    graph.set_entry_point("retrieve")           # START → retrieve
    graph.add_edge("retrieve", "reason")        # retrieve → reason
    graph.add_edge("reason", "check_confidence")  # reason → check

    # This is a CONDITIONAL edge — the function decides the path
    graph.add_conditional_edges(
        "check_confidence",           # From this node...
        route_after_confidence_check, # ...call this function to decide...
        {                             # ...and map results to nodes
            "respond": "respond",
            "human_review": "human_review",
        }
    )

    # Both final nodes lead to END
    graph.add_edge("respond", END)
    graph.add_edge("human_review", END)

    # Compile the graph into a runnable object
    compiled = graph.compile()
    print("  Graph compiled and ready.")
    return compiled


# ══════════════════════════════════════════════════════════
# MAIN FUNCTION: Run the agent on a question
# ══════════════════════════════════════════════════════════
def run_agent(question: str, agent_graph) -> dict:
    """
    Runs the full agent pipeline on a user question.

    Returns a dict with the answer and metadata.
    """
    print(f"\n{'='*60}")
    print(f"QUESTION: {question}")
    print(f"{'='*60}")

    # Create the initial state — this is what gets passed to
    # the first node (retrieve)
    initial_state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "original_question": question,
        "step_count": 0,
        "final_answer": "",
        "confidence": "",
        "needs_human_review": False,
        "sources": [],
    }

    # Run the graph — LangGraph handles all the node transitions
    final_state = agent_graph.invoke(initial_state)

    print(f"\n{'='*60}")
    print(f"ANSWER: {final_state['final_answer']}")
    print(f"STEPS TAKEN: {final_state['step_count']}")
    print(f"{'='*60}\n")

    return final_state
