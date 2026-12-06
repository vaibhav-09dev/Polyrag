import hashlib
import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pinecone import EmbedQuery, Pinecone

load_dotenv()

_RESERVED_KEYS = {"_id", "_score", "chunk_text"}


@lru_cache(maxsize=1)
def get_index():
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")

    if not api_key or not index_name:
        raise ValueError("Missing Pinecone environment variables")

    pc = Pinecone(api_key=api_key)
    return pc.index(index_name)


def _get_namespace(namespace: str | None = None) -> str:
    return namespace or os.getenv("PINECONE_NAMESPACE", "default")


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if key in _RESERVED_KEYS or value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            cleaned[key] = value
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


def _make_doc_id(chunk: Document, idx: int) -> str:
    source = str(chunk.metadata.get("source", ""))
    page = str(chunk.metadata.get("page", ""))
    raw = f"{source}:{page}:{idx}:{chunk.page_content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def add_documents(chunks: list[Document], namespace: str | None = None) -> list[str]:
    if not chunks:
        return []

    index = get_index()
    ns = _get_namespace(namespace)

    documents = []
    for idx, chunk in enumerate(chunks):
        doc = {
            "_id": _make_doc_id(chunk, idx),
            "chunk_text": chunk.page_content,
            **_sanitize_metadata(chunk.metadata),
        }
        documents.append(doc)

    result = index.documents.batch_upsert(
        namespace=ns,
        documents=documents,
    )

    if result.has_errors:
        first_err = result.errors[0].error_message
        raise RuntimeError(
            f"Failed to upsert {result.failed_item_count} document(s): {first_err}"
        )

    return [doc["_id"] for doc in documents]


class PineconeDocumentRetriever(BaseRetriever):
    index: Any
    namespace: str = "default"
    k: int = 5
    filter_expr: dict[str, Any] | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        response = self.index.documents.search(
            namespace=self.namespace,
            top_k=self.k,
            score_by=[EmbedQuery(field="chunk_text", query=query)],
            include_fields=["*"],
            filter=self.filter_expr,
        )

        docs: list[Document] = []
        for match in response.matches:
            data = match.to_dict()
            text = data.pop("chunk_text", "")
            doc_id = data.pop("_id", None)
            score = data.pop("_score", None)
            if doc_id is not None:
                data["doc_id"] = doc_id
            if score is not None:
                data["score"] = score
            docs.append(Document(page_content=text, metadata=data))

        return docs


def get_retriever(
    k: int = 5,
    namespace: str | None = None,
    filter_expr: dict[str, Any] | None = None,
) -> PineconeDocumentRetriever:
    return PineconeDocumentRetriever(
        index=get_index(),
        namespace=_get_namespace(namespace),
        k=k,
        filter_expr=filter_expr,
    )