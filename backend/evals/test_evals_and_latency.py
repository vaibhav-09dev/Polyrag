"""Unit tests for latency instrumentation and RAG evaluation suite."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.evals.evaluators import (
    compute_latency_stats,
    score_citations,
    score_keywords,
    score_language_accuracy,
    score_retrieval_relevance,
)
from backend.evals.run_evals import run_evaluation
from backend.rag.nodes import timed_node


class TestLatencyAndEvals(unittest.TestCase):
    def test_timed_node_accumulates_latency(self):
        @timed_node("retrieve")
        def fake_retrieve(state):
            return {"documents": ["doc1"]}

        state = {"latency_ms": {}}
        first = fake_retrieve(state)
        self.assertIn("retrieve", first["latency_ms"])
        self.assertGreaterEqual(first["latency_ms"]["retrieve"], 0.0)

        second = fake_retrieve({"latency_ms": first["latency_ms"]})
        self.assertGreaterEqual(second["latency_ms"]["retrieve"], first["latency_ms"]["retrieve"])

    def test_evaluators_and_latency_stats(self):
        self.assertEqual(score_language_accuracy("hi", "HI"), 1.0)
        self.assertEqual(score_language_accuracy("en", "hi"), 0.0)
        self.assertEqual(score_retrieval_relevance(True, True, 2), 1.0)
        self.assertEqual(score_retrieval_relevance(False, False, 0), 1.0)
        self.assertEqual(score_citations(True, [{"id": 1}], "Answer [1]."), 1.0)
        self.assertEqual(score_citations(True, [{"id": 1}], "Answer without inline."), 0.5)
        self.assertEqual(score_keywords(["solar", "panel"], "A solar panel works."), 1.0)

        stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(stats["count"], 5)
        self.assertEqual(stats["p50_ms"], 30.0)
        self.assertEqual(stats["min_ms"], 10.0)
        self.assertEqual(stats["max_ms"], 50.0)

    def test_mock_evaluation_runner(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "report.json"
            report = run_evaluation(use_mock=True, use_llm_judge=False, output_path=out_file)
            self.assertTrue(out_file.exists())
            self.assertEqual(report["num_cases"], 5)
            self.assertEqual(report["summary_metrics"]["language_accuracy"], 1.0)
            self.assertEqual(report["summary_metrics"]["retrieval_relevance"], 1.0)
            self.assertIn("p50_ms", report["latency_summary_ms"])
            self.assertIn("retrieve", report["stage_latency_means_ms"])

    def test_chat_endpoint_returns_latency_and_header(self):
        from backend import main as backend_main

        fake_result = {
            "detected_language": "en",
            "response_language": "en",
            "answer": "AI is intelligence [1].",
            "citations": [{"id": 1, "source": "sample.pdf", "page": 1}],
            "retry_count": 0,
            "answer_supported": True,
            "latency_ms": {"detect_language": 5.0, "retrieve": 12.0},
            "error": None,
        }

        with patch.object(backend_main, "get_index", return_value=None), patch.object(
            backend_main.rag_graph, "invoke", return_value=fake_result
        ):
            with TestClient(backend_main.app) as client:
                resp = client.post("/chat", json={"question": "What is AI?", "language": "auto"})

        self.assertEqual(resp.status_code, 200)
        self.assertIn("X-Process-Time-Ms", resp.headers)
        body = resp.json()
        self.assertIn("latency_ms", body)
        self.assertGreaterEqual(body["latency_ms"], 0.0)
        self.assertEqual(body["stage_latencies_ms"], {"detect_language": 5.0, "retrieve": 12.0})


if __name__ == "__main__":
    unittest.main()
