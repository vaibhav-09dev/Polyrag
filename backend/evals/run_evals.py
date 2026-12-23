"""CLI evaluation runner for PolyRAG.

Usage:
    python -m backend.evals.run_evals
    python -m backend.evals.run_evals --mock
    python -m backend.evals.run_evals --no-llm-judge
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from backend.evals.evaluators import (
    compute_latency_stats,
    judge_answer_relevance,
    judge_faithfulness,
    score_citations,
    score_keywords,
    score_language_accuracy,
    score_retrieval_relevance,
)

DEFAULT_DATASET = Path(__file__).parent / "dataset.json"
RESULTS_DIR = Path(__file__).parent / "results"


class _MockDoc:
    def __init__(self, page_content: str, metadata: dict[str, Any]):
        self.page_content = page_content
        self.metadata = metadata


def _mock_invoke(state: dict[str, Any]) -> dict[str, Any]:
    """Deterministic offline mock of rag_graph for CI/unit verification."""
    q = state["question"]
    lang = state["language"]
    if lang != "auto":
        resp_lang = lang
        det_lang = "unknown"
    elif any("\u0900" <= ch <= "\u097f" for ch in q):
        resp_lang = det_lang = "hi"
    else:
        resp_lang = det_lang = "en"

    is_oos = "stock price" in q.lower()
    if is_oos:
        return {
            "detected_language": det_lang,
            "response_language": resp_lang,
            "documents": [],
            "relevant": False,
            "retry_count": 2,
            "answer": "I couldn't find sufficient information in the uploaded documents to answer this question.",
            "citations": [],
            "answer_supported": True,
            "latency_ms": {
                "detect_language": 12.0,
                "retrieve": 45.0,
                "grade": 38.0,
                "rewrite": 22.0,
                "generate": 5.0,
                "validate": 1.0,
            },
        }

    doc = _MockDoc(
        "Artificial Intelligence mimics human intelligence. Solar panels convert sunlight into electricity. Rechargeable batteries can be recharged.",
        {"source": "sample.pdf", "page": 0},
    )
    return {
        "detected_language": det_lang,
        "response_language": resp_lang,
        "documents": [doc],
        "relevant": True,
        "retry_count": 0,
        "answer": f"Based on the document [1]: {q} — Artificial intelligence and solar electricity are covered.",
        "citations": [{"id": 1, "source": "sample.pdf", "page": 1}],
        "answer_supported": True,
        "latency_ms": {
            "detect_language": 10.5,
            "retrieve": 25.0,
            "grade": 18.2,
            "generate": 32.4,
            "validate": 15.1,
        },
    }


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET,
    use_mock: bool = False,
    use_llm_judge: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run evaluations across the dataset and return aggregated metrics + latency stats."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    if use_mock:
        invoke_fn = _mock_invoke
        llm = None
    else:
        from backend.rag.graph import rag_graph
        from backend.rag.nodes import llm as rag_llm

        invoke_fn = rag_graph.invoke
        llm = rag_llm if use_llm_judge else None

    results: list[dict[str, Any]] = []
    stage_buckets: dict[str, list[float]] = {}

    for case in cases:
        initial_state = {
            "question": case["question"],
            "language": case.get("language", "auto"),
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
            "error": None,
        }

        t0 = time.perf_counter()
        output = invoke_fn(initial_state)
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        stage_timings = output.get("latency_ms", {})
        for stage, dur in stage_timings.items():
            stage_buckets.setdefault(stage, []).append(float(dur))

        docs = output.get("documents", [])
        context = "\n\n".join(getattr(d, "page_content", str(d)) for d in docs)
        answer = output.get("answer", "")

        metrics: dict[str, Any] = {
            "language_accuracy": score_language_accuracy(
                case.get("expected_language", ""),
                output.get("response_language", ""),
            ),
            "retrieval_relevance": score_retrieval_relevance(
                case.get("expect_relevant", True),
                bool(output.get("relevant", False)),
                len(docs),
            ),
            "citation_score": score_citations(
                case.get("expect_relevant", True),
                output.get("citations", []),
                answer,
            ),
            "answer_supported": 1.0 if output.get("answer_supported") else 0.0,
        }

        kw_score = score_keywords(case.get("expected_keywords", []), answer)
        if kw_score is not None:
            metrics["keyword_recall"] = kw_score

        if llm is not None:
            faith = judge_faithfulness(llm, case["question"], context, answer)
            rel = judge_answer_relevance(
                llm,
                case["question"],
                answer,
                case.get("reference_answer", ""),
            )
            metrics["faithfulness"] = faith["score"]
            metrics["faithfulness_reason"] = faith["reason"]
            metrics["answer_relevance"] = rel["score"]
            metrics["answer_relevance_reason"] = rel["reason"]

        results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "response_language": output.get("response_language", ""),
                "retry_count": output.get("retry_count", 0),
                "total_ms": total_ms,
                "stage_latencies_ms": stage_timings,
                "metrics": metrics,
            }
        )

    def _avg(key: str) -> float | None:
        vals = [r["metrics"][key] for r in results if key in r["metrics"]]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary_metrics = {
        k: v
        for k, v in {
            "language_accuracy": _avg("language_accuracy"),
            "retrieval_relevance": _avg("retrieval_relevance"),
            "citation_score": _avg("citation_score"),
            "answer_supported_rate": _avg("answer_supported"),
            "keyword_recall": _avg("keyword_recall"),
            "faithfulness": _avg("faithfulness"),
            "answer_relevance": _avg("answer_relevance"),
        }.items()
        if v is not None
    }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "mock" if use_mock else "live",
        "num_cases": len(results),
        "summary_metrics": summary_metrics,
        "latency_summary_ms": compute_latency_stats(r["total_ms"] for r in results),
        "stage_latency_means_ms": {
            stage: round(sum(vals) / len(vals), 2)
            for stage, vals in stage_buckets.items()
        },
        "cases": results,
    }

    if output_path is None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = RESULTS_DIR / f"eval_{stamp}.json"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(output_path)
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== PolyRAG Evaluation ({report['mode']} | {report['num_cases']} cases) ===")
    print("Metrics:")
    for name, val in report["summary_metrics"].items():
        print(f"  - {name}: {val:.3f}")
    lat = report["latency_summary_ms"]
    print(
        f"Latency (total): mean={lat['mean_ms']}ms | p50={lat['p50_ms']}ms | "
        f"p95={lat['p95_ms']}ms | max={lat['max_ms']}ms"
    )
    if report["stage_latency_means_ms"]:
        stages = ", ".join(
            f"{k}={v}ms" for k, v in report["stage_latency_means_ms"].items()
        )
        print(f"Stage means: {stages}")
    print(f"Saved report -> {report['output_path']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PolyRAG evaluations and latency benchmarks.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--mock", action="store_true", help="Run offline with mocked RAG responses")
    parser.add_argument("--no-llm-judge", action="store_true", help="Skip LLM-as-a-judge metrics")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        use_mock=args.mock,
        use_llm_judge=not args.no_llm_judge,
        output_path=args.output,
    )
    _print_summary(report)


if __name__ == "__main__":
    main()
