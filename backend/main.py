import logging
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from backend.database.vectorstore import add_documents, get_index
from backend.ingestion.loader import load_pdf
from backend.rag.graph import rag_graph

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("polyrag")

REQUIRED_ENV_VARS = ("PINECONE_API_KEY", "PINECONE_INDEX_NAME", "GROQ_API_KEY")


# -----------------------------
# FastAPI application
# -----------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = [var for var in REQUIRED_ENV_VARS if not os.getenv(var)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    get_index()
    logger.info("PolyRAG API started successfully!")
    yield
    logger.info("PolyRAG API stopped.")


app = FastAPI(
    title="PolyRAG - Multilingual Corrective RAG",
    description="A multilingual RAG system using LangGraph and Pinecone",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


# -----------------------------
# Request & Response schemas
# -----------------------------

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    language: str = "auto"

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank")
        return cleaned

    @field_validator("language")
    @classmethod
    def normalize_language(cls, value: str) -> str:
        cleaned = value.strip().lower()
        return cleaned or "auto"


class ChatResponse(BaseModel):
    success: bool
    question: str
    detected_language: str
    response_language: str
    answer: str
    citations: list[dict[str, Any]]
    retry_count: int
    answer_supported: bool
    latency_ms: float = 0.0
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class UploadResponse(BaseModel):
    success: bool
    filename: str
    chunks_stored: int
    latency_ms: float = 0.0


# -----------------------------
# Health check endpoints
# -----------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to PolyRAG API",
        "status": "running",
    }


@app.get("/health")
def health_check():
    missing = [var for var in REQUIRED_ENV_VARS if not os.getenv(var)]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Unhealthy: missing {', '.join(missing)}",
        )
    return {"status": "healthy"}


# -----------------------------
# PDF upload endpoint
# -----------------------------

@app.post("/upload", response_model=UploadResponse)
def upload_pdf(file: UploadFile = File(...)):
    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path = None
    start = time.perf_counter()
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        chunks = load_pdf(tmp_path)
        for chunk in chunks:
            chunk.metadata["source"] = filename

        ids = add_documents(chunks)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info("Uploaded %s (%d chunks) in %.2fms", filename, len(ids), elapsed_ms)
        return UploadResponse(
            success=True,
            filename=filename,
            chunks_stored=len(ids),
            latency_ms=elapsed_ms,
        )

    except HTTPException:
        raise
    except Exception:
        logger.exception("PDF upload failed for %s", filename)
        raise HTTPException(status_code=500, detail="Failed to ingest PDF.")
    finally:
        file.file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# -----------------------------
# Chat endpoint
# -----------------------------

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    start = time.perf_counter()
    try:
        initial_state = {
            "question": request.question,
            "language": request.language,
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

        result = rag_graph.invoke(initial_state)
        total_ms = round((time.perf_counter() - start) * 1000, 2)
        stage_latencies = result.get("latency_ms", {})
        logger.info("Chat completed in %.2fms | stages=%s", total_ms, stage_latencies)

        return ChatResponse(
            success=True,
            question=request.question,
            detected_language=result.get("detected_language", ""),
            response_language=result.get("response_language", ""),
            answer=result.get("answer", ""),
            citations=result.get("citations", []),
            retry_count=result.get("retry_count", 0),
            answer_supported=result.get("answer_supported", False),
            latency_ms=total_ms,
            stage_latencies_ms=stage_latencies,
            error=result.get("error"),
        )

    except Exception:
        logger.exception("RAG processing failed")
        raise HTTPException(
            status_code=500,
            detail="RAG processing failed. Check server logs for details.",
        )


# -----------------------------
# Run application
# -----------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "true").lower() == "true",
    )
