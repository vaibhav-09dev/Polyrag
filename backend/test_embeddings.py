import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

info = pc.indexes.describe("polyrag-vector")
print(info)

index = pc.index("polyrag-vector")

text = "Pinecone is a vector database."

index.documents.upsert(
    namespace="test",
    documents=[
        {
            "_id": "test-1",
            "chunk_text": text,
        }
    ],
)
print("Upsert OK")