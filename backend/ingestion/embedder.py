import os
from functools import lru_cache

import torch
from langchain_huggingface import HuggingFaceEmbeddings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    device = os.getenv("EMBEDDING_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    return HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        model_kwargs={"device": device},
        encode_kwargs={
            "prompt": "passage: ",
            "normalize_embeddings": True,
            "batch_size": 32,
        },
        query_encode_kwargs={
            "prompt": "query: ",
            "normalize_embeddings": True,
        },
    )