
from langgraph.graph import StateGraph, START, END

from backend.rag.state import RAGState

from backend.rag.nodes import (
    detect_language,
    retrieve,
    grade_documents,
    rewrite_query,
    generate_answer,
    validate_answer
)


# ----------------------------------
# 1. Conditional routing
# ----------------------------------

def check_relevance(state: RAGState):

    if state["relevant"]:
        return "generate"

    if state["retry_count"] < 2:
        return "rewrite"

    # Stop retrying after two attempts
    return "generate"


# ----------------------------------
# 2. Create workflow
# ----------------------------------

builder = StateGraph(RAGState)


# Register nodes
builder.add_node("detect_language", detect_language)

builder.add_node("retrieve", retrieve)

builder.add_node("grade", grade_documents)

builder.add_node("rewrite", rewrite_query)

builder.add_node("generate", generate_answer)

builder.add_node("validate", validate_answer)


# ----------------------------------
# 3. Define edges
# ----------------------------------

builder.add_edge(START, "detect_language")

builder.add_edge("detect_language", "retrieve")

builder.add_edge("retrieve", "grade")


# Conditional routing after grading
builder.add_conditional_edges(
    "grade",
    check_relevance,
    {
        "generate": "generate",
        "rewrite": "rewrite"
    }
)


# Rewritten query goes back to retrieval
builder.add_edge("rewrite", "retrieve")


# Generate answer and validate it
builder.add_edge("generate", "validate")

builder.add_edge("validate", END)


# ----------------------------------
# 4. Compile graph
# ----------------------------------

rag_graph = builder.compile()


# ----------------------------------
# 5. Optional local testing
# ----------------------------------

if __name__ == "__main__":

    initial_state = {
        "question": "Company ki leave policy kya hai?",
        "language": "auto",
        "detected_language": "",
        "response_language": "",
        "documents": [],
        "rewritten_question": "",
        "answer": "",
        "retry_count": 0,
        "relevant": False,
        "answer_supported": False,
        "citations": [],
        "latency_ms": {},
        "error": None
    }

    import time
    t0 = time.perf_counter()
    result = rag_graph.invoke(initial_state)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)

    print("\nFINAL ANSWER:")
    print(result["answer"])

    print("\nCITATIONS:")
    print(result["citations"])

    print("\nRETRIES:")
    print(result["retry_count"])

    print(f"\nLATENCY: total={total_ms}ms | stages={result.get('latency_ms', {})}")
