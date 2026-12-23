"""Evaluation metrics and LLM-as-a-judge scorers for PolyRAG."""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


class JudgeScore(BaseModel):
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized score between 0.0 (worst) and 1.0 (best)",
    )
    reason: str = Field(description="Brief justification for the score")


FAITHFULNESS_PROMPT = """
You are evaluating faithfulness (groundedness) of a RAG answer.
Score from 0.0 to 1.0 whether every factual claim in the answer is supported by the context.
If the context is empty and the answer honestly states that information was not found, score 1.0.

Question: {question}
Context:
{context}

Answer:
{answer}
"""

RELEVANCE_PROMPT = """
You are evaluating answer quality and relevance for a multilingual RAG system.
Score from 0.0 to 1.0 how well the answer addresses the question and matches the reference answer (if provided).
Ignore language/script differences if the requested language matches the question or user preference.

Question: {question}
Reference answer: {reference_answer}
Generated answer: {answer}
"""


def score_language_accuracy(expected_lang: str, actual_lang: str) -> float:
    """Return 1.0 if response language matches expected ISO 639-1 code."""
    if not expected_lang:
        return 1.0
    return 1.0 if expected_lang.strip().lower() == (actual_lang or "").strip().lower() else 0.0


def score_retrieval_relevance(
    expect_relevant: bool,
    actual_relevant: bool,
    num_docs: int,
) -> float:
    """Check whether retrieval + grading matched expected answerability."""
    if expect_relevant:
        return 1.0 if (actual_relevant and num_docs > 0) else 0.0
    return 1.0 if not actual_relevant else 0.0


def score_citations(
    expect_relevant: bool,
    citations: list[dict[str, Any]],
    answer: str,
) -> float:
    """Verify citations exist and are referenced in the answer when answerable."""
    if not expect_relevant:
        return 1.0 if not citations else 0.0
    if not citations:
        return 0.0
    has_inline_ref = bool(re.search(r"\[\d+\]", answer or ""))
    return 1.0 if has_inline_ref else 0.5


def score_keywords(expected_keywords: list[str], answer: str) -> float | None:
    """Return fraction of expected keywords present (case-insensitive), or None if empty."""
    if not expected_keywords:
        return None
    lowered = (answer or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return round(hits / len(expected_keywords), 3)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile for a non-empty list of numbers."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(sorted_vals[lo], 2)
    weight = rank - lo
    return round(sorted_vals[lo] * (1 - weight) + sorted_vals[hi] * weight, 2)


def compute_latency_stats(latencies_ms: Iterable[float]) -> dict[str, float]:
    """Compute summary latency statistics in milliseconds."""
    vals = [float(v) for v in latencies_ms]
    if not vals:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": len(vals),
        "min_ms": round(min(vals), 2),
        "mean_ms": round(sum(vals) / len(vals), 2),
        "p50_ms": percentile(vals, 50),
        "p95_ms": percentile(vals, 95),
        "max_ms": round(max(vals), 2),
    }


def judge_faithfulness(
    llm: Any,
    question: str,
    context: str,
    answer: str,
) -> dict[str, Any]:
    """Use an LLM judge to score answer groundedness in retrieved context."""
    prompt = ChatPromptTemplate.from_template(FAITHFULNESS_PROMPT)
    judge = llm.with_structured_output(JudgeScore, method="json_schema")
    result = (prompt | judge).invoke(
        {
            "question": question,
            "context": context or "(no context retrieved)",
            "answer": answer,
        }
    )
    return {"score": round(float(result.score), 3), "reason": result.reason}


def judge_answer_relevance(
    llm: Any,
    question: str,
    answer: str,
    reference_answer: str = "",
) -> dict[str, Any]:
    """Use an LLM judge to score answer quality and relevance."""
    prompt = ChatPromptTemplate.from_template(RELEVANCE_PROMPT)
    judge = llm.with_structured_output(JudgeScore, method="json_schema")
    result = (prompt | judge).invoke(
        {
            "question": question,
            "reference_answer": reference_answer or "(none provided)",
            "answer": answer,
        }
    )
    return {"score": round(float(result.score), 3), "reason": result.reason}
