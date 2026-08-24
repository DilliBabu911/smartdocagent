# ============================================================
# evaluation/evaluator.py
# WHAT THIS DOES: Measures how well our agent answers questions
#                 using golden datasets and automated scoring.
# ============================================================
#
# CONCEPT — WHY EVALUATION MATTERS:
#   An AI that works in a demo might fail on real questions.
#   Evaluation is how you PROVE your system works.
#   Recruiters and managers will ask: "How do you know it's good?"
#   Your answer: "We measure it with these specific metrics."
#
#   THREE things we measure:
#   1. Faithfulness    — Did the AI make things up, or only use the docs?
#   2. Answer Relevance — Did the AI actually answer the question asked?
#   3. Context Recall   — Did we retrieve the right documents?
#
# ============================================================

from typing import List, Dict
from datetime import datetime


# ── Golden Dataset ────────────────────────────────────────
# These are test cases where WE know the right answer.
# We created these with a domain expert (HR, IT team).
# If the agent's answers match these, the system is working.
GOLDEN_DATASET = [
    {
        "question": "How many days of annual leave do employees get?",
        "ground_truth": "Employees get 15 days of paid annual leave per year.",
        "expected_sources": ["sample_docs.txt"],
    },
    {
        "question": "How do I reset my password?",
        "ground_truth": "Go to it-portal.company.com and click Forgot Password.",
        "expected_sources": ["sample_docs.txt"],
    },
    {
        "question": "What is the maximum expense for meals during travel?",
        "ground_truth": "Meals during business travel are reimbursed up to $50 per day.",
        "expected_sources": ["sample_docs.txt"],
    },
    {
        "question": "How far in advance must I apply for leave?",
        "ground_truth": "Leave must be applied for at least 3 days in advance.",
        "expected_sources": ["sample_docs.txt"],
    },
]


def simple_faithfulness_score(answer: str, context: str) -> float:
    """
    Simple faithfulness check: does the answer only use
    information that exists in the retrieved context?

    REAL RAGAS does this with an LLM judge.
    This simplified version checks keyword overlap.

    WHY faithfulness matters:
        If the AI says "You get 20 days of leave" but the doc
        says "15 days", that's a hallucination. Faithfulness
        measures how often that happens.
    """
    # Convert both to lowercase for comparison
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    # Count how many answer words appear in the context
    overlap = len(answer_words.intersection(context_words))
    score = min(overlap / max(len(answer_words), 1), 1.0)
    return round(score, 3)


def simple_relevance_score(question: str, answer: str) -> float:
    """
    Simple relevance check: does the answer address the question?

    REAL RAGAS uses an LLM to judge this.
    This simplified version checks if key question words
    appear in the answer.
    """
    # Extract important words from question (skip common words)
    stop_words = {"how", "what", "when", "where", "who", "is", "are",
                  "the", "a", "an", "do", "i", "my", "for", "to"}
    question_words = set(
        w.lower() for w in question.split()
        if w.lower() not in stop_words
    )

    answer_lower = answer.lower()
    matched = sum(1 for w in question_words if w in answer_lower)
    score = matched / max(len(question_words), 1)
    return round(min(score, 1.0), 3)


def run_evaluation(agent_run_func, agent_graph) -> Dict:
    """
    Runs all golden dataset test cases through the agent
    and measures performance.

    In production this would use RAGAS:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy

    For this learning project we use simplified versions.
    """
    print("\n" + "="*60)
    print("RUNNING EVALUATION ON GOLDEN DATASET")
    print("="*60)

    results = []
    total_faithfulness = 0.0
    total_relevance = 0.0
    passed = 0

    for i, test_case in enumerate(GOLDEN_DATASET, 1):
        question = test_case["question"]
        ground_truth = test_case["ground_truth"]

        print(f"\nTest {i}: {question}")

        # Run the agent on this test question
        state = agent_run_func(question, agent_graph)
        agent_answer = state.get("final_answer", "")

        # Score the answer
        # For faithfulness we'd need the retrieved context
        # Here we approximate using the ground truth as proxy
        faithfulness = simple_faithfulness_score(agent_answer, ground_truth)
        relevance = simple_relevance_score(question, agent_answer)

        # A test "passes" if both scores are above 0.5
        passed_test = faithfulness >= 0.5 and relevance >= 0.5
        if passed_test:
            passed += 1

        result = {
            "question": question,
            "agent_answer": agent_answer[:200] + "..." if len(agent_answer) > 200 else agent_answer,
            "ground_truth": ground_truth,
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "passed": passed_test,
        }
        results.append(result)

        total_faithfulness += faithfulness
        total_relevance += relevance

        status = "PASS" if passed_test else "FAIL"
        print(f"  Faithfulness: {faithfulness:.2f} | Relevance: {relevance:.2f} | {status}")

    # Summary metrics
    n = len(GOLDEN_DATASET)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_tests": n,
        "passed": passed,
        "pass_rate": round(passed / n, 3),
        "avg_faithfulness": round(total_faithfulness / n, 3),
        "avg_answer_relevance": round(total_relevance / n, 3),
        "results": results,
    }

    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY")
    print(f"  Pass Rate:        {summary['pass_rate']:.0%} ({passed}/{n})")
    print(f"  Avg Faithfulness: {summary['avg_faithfulness']:.2f}")
    print(f"  Avg Relevance:    {summary['avg_answer_relevance']:.2f}")
    print(f"{'='*60}\n")

    return summary
