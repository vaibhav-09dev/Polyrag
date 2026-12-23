
from functools import wraps
import os
import time

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from backend.database.vectorstore import get_retriever

from backend.rag.state import RAGState
from backend.rag.prompts import (
    LANGUAGE_PROMPT,
    GRADING_PROMPT,
    REWRITE_PROMPT,
    ANSWER_PROMPT,
    VALIDATION_PROMPT
)

load_dotenv()


# ----------------------------------
# 1. Initialize LLM
# ----------------------------------

llm = ChatGroq(
    model=os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    ),
    temperature=0
)


# ----------------------------------
# 2. Structured output schemas
# ----------------------------------

class LanguageOutput(BaseModel):
    language_code: str = Field(
        description="Detected ISO 639-1 language code"
    )


class RelevanceOutput(BaseModel):
    relevant: bool = Field(
        description="Whether the document is relevant"
    )

    reason: str = Field(
        description="Reason for the relevance decision"
    )


class ValidationOutput(BaseModel):
    supported: bool = Field(
        description="Whether the answer is supported by context"
    )

    reason: str = Field(
        description="Reason for the validation result"
    )


# ----------------------------------
# 2b. Latency timing helper
# ----------------------------------

def timed_node(stage_name: str):
    """Measure node execution time in ms and accumulate into state['latency_ms']."""
    def decorator(func):
        @wraps(func)
        def wrapper(state: RAGState) -> dict:
            start = time.perf_counter()
            result = func(state)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            timings = dict(state.get("latency_ms") or {})
            timings[stage_name] = round(timings.get(stage_name, 0.0) + elapsed_ms, 2)
            result["latency_ms"] = timings
            return result
        return wrapper
    return decorator


# ----------------------------------
# 3. Language detection
# ----------------------------------

@timed_node("detect_language")
def detect_language(state: RAGState):

    selected_language = state.get("language", "auto")

    # Use the user's preferred language if specified
    if selected_language.lower() != "auto":
        return {
            "detected_language": "unknown",
            "response_language": selected_language
        }

    prompt = ChatPromptTemplate.from_messages([
        ("system", LANGUAGE_PROMPT),
        ("human", "{question}")
    ])

    detector = llm.with_structured_output(
        LanguageOutput,
        method="json_schema",
    )

    result = (prompt | detector).invoke({
        "question": state["question"]
    })

    language = result.language_code.lower()

    return {
        "detected_language": language,
        "response_language": language
    }


# ----------------------------------
# 4. Retrieve documents from Pinecone
# ----------------------------------

@timed_node("retrieve")
def retrieve(state: RAGState):

    retriever = get_retriever()

    query = (
        state.get("rewritten_question")
        or state["question"]
    )

    documents = retriever.invoke(query)

    return {
        "documents": documents,
        "relevant": False,
        "citations": []
    }


# ----------------------------------
# 5. Grade retrieved documents
# ----------------------------------

@timed_node("grade")
def grade_documents(state: RAGState):

    question = (
        state.get("rewritten_question")
        or state["question"]
    )

    documents = state.get("documents", [])

    if not documents:
        return {
            "relevant": False,
            "error": "No documents retrieved"
        }

    prompt = ChatPromptTemplate.from_template(
        GRADING_PROMPT
    )

    grader = llm.with_structured_output(
        RelevanceOutput,
        method="json_schema",
    )

    relevant_documents = []

    for doc in documents:

        try:
            result = (prompt | grader).invoke({
                "question": question,
                "document": doc.page_content
            })

            if result.relevant:
                relevant_documents.append(doc)

        except Exception as e:
            print("Grading error:", e)

    is_relevant = len(relevant_documents) > 0

    return {
        "documents": relevant_documents,
        "relevant": is_relevant,
        "error": None if is_relevant else "No relevant documents found"
    }


# ----------------------------------
# 6. Rewrite query
# ----------------------------------

@timed_node("rewrite")
def rewrite_query(state: RAGState):

    prompt = ChatPromptTemplate.from_template(
        REWRITE_PROMPT
    )

    chain = prompt | llm

    result = chain.invoke({
        "question": state["question"]
    })

    improved_query = result.content.strip()

    print("Original:", state["question"])
    print("Rewritten:", improved_query)

    return {
        "rewritten_question": improved_query,
        "retry_count": state["retry_count"] + 1
    }


# ----------------------------------
# 7. Generate answer
# ----------------------------------

@timed_node("generate")
def generate_answer(state: RAGState):

    documents = state.get("documents", [])

    if not state.get("relevant") or not documents:
        return {
            "answer": (
                "I couldn't find sufficient information "
                "in the uploaded documents to answer this question."
            ),
            "citations": [],
            "answer_supported": True
        }

    context_parts = []
    citations = []

    for i, doc in enumerate(documents, start=1):

        metadata = doc.metadata

        source = metadata.get("source", "Unknown")
        page = metadata.get("page")

        # PyMuPDFLoader usually uses zero-based page numbers (Pinecone returns floats)
        if isinstance(page, (int, float)):
            page = int(page) + 1

        citation = {
            "id": i,
            "source": source,
            "page": page
        }

        citations.append(citation)

        context_parts.append(
            f"[{i}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    prompt = ChatPromptTemplate.from_template(
        ANSWER_PROMPT
    )

    chain = prompt | llm

    result = chain.invoke({
        "question": state["question"],
        "language": state["response_language"],
        "context": context
    })

    return {
        "answer": result.content,
        "citations": citations
    }


# ----------------------------------
# 8. Validate generated answer
# ----------------------------------

@timed_node("validate")
def validate_answer(state: RAGState):

    documents = state.get("documents", [])

    # No retrieved evidence: the fallback answer is valid
    if not documents:
        return {
            "answer_supported": True
        }

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    prompt = ChatPromptTemplate.from_template(
        VALIDATION_PROMPT
    )

    validator = llm.with_structured_output(
        ValidationOutput,
        method="json_schema",
    )

    try:
        result = (prompt | validator).invoke({
            "question": state["question"],
            "context": context,
            "answer": state["answer"]
        })

        if not result.supported:
            return {
                "answer_supported": False,
                "answer": (
                    "I could not verify the generated answer "
                    "against the uploaded documents. "
                    "Please try rephrasing your question."
                )
            }

        return {
            "answer_supported": True
        }

    except Exception as e:
        print("Validation error:", e)

        # Fail closed: don't present an unvalidated answer
        return {
            "answer_supported": False,
            "answer": (
                "I couldn't validate the generated answer. "
                "Please try again."
            )
        }
