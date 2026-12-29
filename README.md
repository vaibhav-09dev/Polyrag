# PolyRAG

A full-stack, **multilingual Corrective RAG (CRAG)** system built with **LangGraph**, **FastAPI**, **Pinecone**, **Groq**, and **Next.js 15**.

PolyRAG automatically detects the user's query language (or uses a selected target language), retrieves relevant PDF chunks from Pinecone, grades each chunk for relevance, rewrites low-relevance queries up to 2 times, and validates the generated answer against retrieved context before returning cited responses.

---

## Key Features

- **Corrective RAG Pipeline (`LangGraph`)**: Stateful 6-node workflow (`detect_language` → `retrieve` → `grade` → `rewrite` → `generate` → `validate`) with conditional retry routing.
- **Multilingual Support**: Auto-detects ISO 639-1 language codes and supports explicit language selection (`en`, `hi`, `es`, `fr`, `de`, `mr`, `ta`, `ar`, and more), including cross-lingual Q&A (e.g., asking in English and answering in Hindi).
- **Fail-Closed Answer Validation**: Uses structured JSON-schema outputs (`ChatGroq` + Pydantic) to grade retrieved chunks and verify that generated answers are grounded in source context; rejects unsupported or out-of-scope claims instead of hallucinating.
- **PDF Ingestion & Page-Level Citations**: Extracts and splits PDFs via `PyMuPDF` (`800`-char chunks, `150`-char overlap), deduplicates with SHA-256 IDs, and returns source filenames and 1-based page citations.
- **Latency Observability & Evaluation Suite**:
  - `@timed_node` decorator tracks per-stage latencies (`stage_latencies_ms`) across retries.
  - FastAPI HTTP middleware injects `X-Process-Time-Ms` response headers and end-to-end `latency_ms`.
  - Automated evaluation runner (`backend/evals/run_evals.py`) computes deterministic metrics, LLM-as-a-judge scores, and `min` / `mean` / `p50` / `p95` / `max` latency statistics.
- **Next.js 15 Frontend**: Drag-and-drop PDF upload, language selector, inline citations, validation status badges, and 4 persistent themes (*Paper & Ink*, *Obsidian*, *Sage & Moss*, *Swiss Grid*).

---

## Architecture

```mermaid
flowchart LR
    A([START]) --> B[detect_language]
    B --> C[retrieve]
    C --> D[grade]
    D -->|relevant or retry_count >= 2| E[generate]
    D -->|not relevant and retry_count < 2| F[rewrite]
    F --> C
    E --> G[validate]
    G --> H([END])
```

---

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn, Pydantic
- **Orchestration & LLM**: LangGraph, LangChain, Groq (`ChatGroq`, default `openai/gpt-oss-120b`)
- **Ingestion & Vector Store**: PyMuPDF (`PyMuPDFLoader`), `RecursiveCharacterTextSplitter`, Pinecone (`documents.batch_upsert` / `documents.search` with `EmbedQuery`)
- **Frontend**: Next.js 15, React 19, Lucide Icons

---

## Project Structure

```text
Polyrag/
├── backend/
│   ├── main.py                  # FastAPI app, /health, /upload, /chat, latency middleware
│   ├── database/
│   │   └── vectorstore.py       # Pinecone index, batch upsert, and custom BaseRetriever
│   ├── ingestion/
│   │   ├── loader.py            # PyMuPDF loader and text chunking (800 / 150)
│   │   └── embedder.py          # HuggingFace embeddings helper
│   ├── rag/
│   │   ├── graph.py             # LangGraph StateGraph & conditional routing
│   │   ├── nodes.py             # Timed CRAG nodes & structured output schemas
│   │   ├── prompts.py           # System/task prompts
│   │   └── state.py             # RAGState TypedDict
│   └── evals/
│       ├── dataset.json         # Multilingual & out-of-scope test cases
│       ├── evaluators.py        # Deterministic & LLM-as-a-judge scorers + latency stats
│       ├── run_evals.py         # CLI eval runner (--mock, --no-llm-judge)
│       └── test_evals_and_latency.py
├── frontend/
│   ├── app/                     # Next.js App Router UI & themes
│   └── lib/api.js               # Backend API client
└── requirements.txt
```

---

## Getting Started

### 1. Environment Variables
Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_pinecone_index_name
PINECONE_NAMESPACE=default
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
CORS_ORIGINS=*
```

### 2. Run the Backend
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload
```
API endpoints:
- `GET /health` — Service & environment health check
- `POST /upload` — Upload and index a `.pdf` document
- `POST /chat` — Ask a question (`{"question": "...", "language": "auto"}`)

### 3. Run the Frontend
```powershell
cd frontend
npm install
npm run dev
```
Optionally set `NEXT_PUBLIC_API_BASE_URL` (defaults to `/api`).

---

## Evaluation & Latency Benchmarks

Run the unit tests (offline mock mode):
```powershell
python -m unittest backend.evals.test_evals_and_latency
```

Run the evaluation suite:
```powershell
# Offline mock run
python -m backend.evals.run_evals --mock --no-llm-judge

# Live evaluation run against Pinecone + Groq
python -m backend.evals.run_evals
```

### Latest Live Evaluation Summary (5 cases: English, Hindi, Cross-lingual, Out-of-scope)
| Metric | Score |
| :--- | :--- |
| Language Accuracy | `1.00` (100%) |
| Retrieval Relevance | `1.00` (100%) |
| Answer Supported Rate | `1.00` (100%) |
| Keyword Recall | `1.00` (100%) |
| Faithfulness (LLM Judge) | `1.00` (100%) |
| Answer Relevance (LLM Judge) | `0.774` |
| Citation Score | `0.60` |

**Latency Breakdown (`eval_20261227_075548.json`)**:
- **End-to-end**: `7.87s` min · `55.30s` p50 · `109.34s` p95 · `122.74s` max
- **Stage means**: `retrieve` `2.37s` · `detect_language` `4.10s` · `validate` `4.22s` · `generate` `4.27s` · `rewrite` `13.01s` · `grade` `40.76s`
