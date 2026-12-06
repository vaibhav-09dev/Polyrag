
from backend.ingestion.loader import load_pdf
from backend.database.vectorstore import add_documents, get_retriever

pdf_path = "sample.pdf"

print("Loading PDF...")

chunks = load_pdf(pdf_path)

print("Total chunks:", len(chunks))

print("Adding documents to Pinecone...")

ids = add_documents(chunks)

print("Stored vectors:", len(ids))

print("\nTesting Hindi retrieval...")

retriever = get_retriever()

results = retriever.invoke(
    "इस दस्तावेज़ में मुख्य विषय क्या है?"
)

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}")
    print("Content:", doc.page_content[:300])
    print("Metadata:", doc.metadata)
