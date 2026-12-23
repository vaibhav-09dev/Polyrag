
from typing import TypedDict, List, Optional, Any, Dict


class RAGState(TypedDict):
    # Original user query
    question: str

    # User-selected language: auto, hi, en, etc.
    language: str

    # Detected language of the original question
    detected_language: str

    # Language used for the final response
    response_language: str

    # Retrieved document chunks
    documents: List[Any]

    # Improved query after rewriting
    rewritten_question: str

    # Generated response
    answer: str

    # Number of retrieval retries
    retry_count: int

    # Whether retrieved documents are relevant
    relevant: bool

    # Whether answer is supported by context
    answer_supported: bool

    # Source citations
    citations: List[dict]

    # Per-stage latency in milliseconds
    latency_ms: Dict[str, float]

    # Error information
    error: Optional[str]
