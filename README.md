# 🌍 PolyRAG – Multilingual Corrective RAG System

**PolyRAG** is an AI-powered multilingual Retrieval-Augmented Generation (RAG) system designed to answer questions from uploaded PDF documents across multiple languages.

Unlike traditional RAG systems, PolyRAG incorporates **Corrective RAG (CRAG)** techniques to evaluate retrieved documents, improve retrieval when necessary, and validate generated answers before presenting them to users.

The system supports multilingual question answering, allowing users to interact with their documents in different languages.

## ✨ Key Features

- **Multilingual Question Answering:** Ask questions in languages such as English, Hindi, and Spanish.
- **PDF-Based Knowledge Retrieval:** Upload PDF documents and retrieve relevant information from their content.
- **Corrective RAG (CRAG):** Evaluates retrieved documents for relevance before generating an answer.
- **Language Detection:** Automatically identifies the language of incoming queries.
- **Response Language Selection:** Allows users to choose their preferred answer language.
- **Retrieval Evaluation:** Grades retrieved documents and triggers query rewriting when retrieval quality is insufficient.
- **Answer Validation:** Checks generated answers against retrieved context.
- **Source Citations:** Provides document references and page numbers to improve transparency.
- **Vector Search:** Uses Pinecone for storing and retrieving document embeddings.

## 🏗️ Architecture

```text
             User
               |
               v
        Next.js Frontend
               |
               v
         FastAPI Backend
               |
               v
         LangGraph Workflow
               |
               v
        Language Detection
               |
               v
        Query Processing
               |
               v
         Pinecone Search
               |
               v
       Document Retrieval
               |
               v
       Document Grading
               |
          +----+----+
          |         |
       Relevant  Not Relevant
          |         |
          |     Query Rewriting
          |         |
          |      Retry Search
          |         |
          +----+----+
               |
               v
        Answer Generation
               |
               v
        Answer Validation
               |
               v
       Multilingual Response
               |
               v
          User Output
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Next.js |
| Backend | FastAPI |
| AI Orchestration | LangGraph |
| LLM Provider | Groq |
| Vector Database | Pinecone |
| Document Processing | PDF extraction |
| Retrieval Approach | RAG + Corrective RAG |
| Version Control | Git & GitHub |

## 📂 Project Structure

```text
PolyRAG/
│
├── backend/
│   ├── database/
│   │   └── vectorstore.py
│   │
│   ├── nodes.py
│   ├── graph.py
│   └── main.py
│
├── frontend/
│   ├── app/
│   ├── components/
│   ├── package.json
│   └── ...
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*The structure above is illustrative; adjust it to match your actual repository.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vaibhav-09dev/Polyrag.git
cd Polyrag
```

### 2. Backend Setup

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root or the location expected by your backend configuration.

```env
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
```

Never commit your `.env` file or expose API keys publicly.

### 4. Run the Backend

```bash
python -m uvicorn backend.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

API Documentation:

`http://127.0.0.1:8000/docs`

### 5. Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:3000`

## 🧠 How PolyRAG Works

**1. Document Ingestion**

PDF documents are processed, split into smaller chunks, converted into embeddings, and stored in Pinecone with metadata such as source filenames and page numbers.

**2. Query Processing**

The system receives a user query and detects its language. It also considers the selected response language.

**3. Document Retrieval**

Pinecone performs vector similarity search to retrieve relevant document chunks.

**4. Corrective Retrieval**

A document grading component evaluates retrieved chunks. If the results are not relevant enough, the system rewrites the query and retries retrieval.

**5. Answer Generation**

The LLM generates an answer grounded in the retrieved document context.

**6. Answer Validation**

The generated response is validated against the retrieved information before being returned with source citations.

## 🌐 Multilingual Capabilities

PolyRAG is designed to support multilingual document interaction.

Example:

| User Query | Expected Response |
|---|---|
| What is Artificial Intelligence? | English |
| आर्टिफिशियल इंटेलिजेंस क्या है? | Hindi |
| ¿Qué es la inteligencia artificial? | Spanish |

Users can also select a preferred response language independently of their query language.

## 🚀 Future Improvements

- Conversation memory for contextual follow-up questions.
- Expanded multilingual embedding support.
- Retrieval evaluation using Precision@K, Recall@K and MRR.
- Latency and response-time monitoring.
- Automated evaluation of answer faithfulness and relevance.
- Support for additional document formats.
- Improved query rewriting and retrieval strategies.

## 👨‍💻 Author

**Vaibhav Singh**

Computer Science Engineering Student | AI/ML Developer

- GitHub: [@vaibhav-09dev](https://github.com/vaibhav-09dev)

---

*PolyRAG – Making knowledge accessible across languages.*
