# 📚 LangChain Document RAG System

A professional **Retrieval-Augmented Generation (RAG)** application built with **FastAPI**, **Streamlit**, **LangChain**, and **ChromaDB**. The system ingests documents, retrieves relevant context, and generates grounded answers with citations for both **single-turn** and **conversational** workflows.

---

## 🚀 Highlights

This version includes three major improvements:

### 1. 🔎 Hybrid Retriever
- Combines **dense vector retrieval** with **BM25 keyword search**
- Uses `EnsembleRetriever` for stronger recall on both semantic and exact-match queries
- Configurable through:
  - `RETRIEVAL_MODE`
  - `BM25_K`
  - `VECTOR_WEIGHT`
  - `BM25_WEIGHT`

### 2. 🛡️ Guardrails
- Blocks prompt injection attempts and clearly malicious input
- Rejects unsafe or ungrounded model outputs
- Adds structured guardrail metadata to API responses
- Helps reduce hallucinations and unsafe responses in production-style usage

### 3. 📊 Evaluation Pipeline
- Offline evaluation using **RAGAS**
- Supports JSON and CSV evaluation datasets
- Tracks core RAG metrics such as:
  - `faithfulness`
  - `context_recall`
  - `answer_relevancy`
  - `context_precision`

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Raw Documents] --> B[Ingestion Pipeline]
    B --> C[Chunking & Embeddings]
    C --> D[Chroma Vector Store]

    U[User Query] --> G[Input Guardrails]
    G --> H[Hybrid Retriever\nVector + BM25]
    H --> L[LLM via LangChain]
    D --> H
    L --> O[Answer + Citations]
    O --> V[Output Guardrails]
    V --> R[FastAPI / Streamlit Response]
```

---

## ✨ Core Features

- **Document ingestion pipeline** for loading, splitting, and indexing files
- **FastAPI backend** for query, chat, and session reset endpoints
- **Streamlit frontend** for interactive usage
- **Conversational RAG** with chat history support
- **Single-turn query mode** for direct question answering
- **Citation formatting** for transparent answers
- **Config-driven architecture** for flexible experimentation
- **Test coverage** across retrieval, ingestion, chains, and services

---

## 📁 Project Structure

```text
app/
├── api/           # FastAPI routes and dependencies
├── chains/        # RAG and conversational chain logic
├── core/          # Settings and logging
├── evaluation/    # RAGAS evaluation pipeline
├── ingestion/     # Loaders, splitters, ingestion workflow
├── llm/           # LLM client and prompts
├── models/        # Request/response schemas
├── retrieval/     # Retriever, reranker, query transform
├── services/      # Guardrails, citations, orchestration
└── vectorstore/   # Chroma and indexing utilities

ui/                # Streamlit application
tests/             # Unit and integration tests
data/              # Raw, processed, and vector DB data
```

---

## ⚙️ Installation

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Create a `.env` file in the project root:

```env
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_DB_PATH=data/vector_db
COLLECTION_NAME=default

CHUNK_SIZE=1000
CHUNK_OVERLAP=200

TOP_K=4
RETRIEVAL_MODE=hybrid
BM25_K=4
VECTOR_WEIGHT=0.6
BM25_WEIGHT=0.4

ENABLE_GUARDRAILS=true
MAX_INPUT_LENGTH=4000
HALLUCINATION_OVERLAP_THRESHOLD=0.18

LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
OPENAI_API_KEY=
```

> If using `ollama`, make sure your local model is available before starting the app.

---

## 📥 Ingest Documents

Place your source files in `data/raw/`, then run the ingestion pipeline:

```bash
python -c "from app.ingestion.pipeline import run_ingestion; run_ingestion('data/raw')"
```

This will:
1. Load documents
2. Split them into chunks
3. Generate embeddings
4. Store them in the configured vector database

---

## ▶️ Run the Application

### Start the FastAPI server

```bash
uvicorn app.main:app --reload
```

API will be available at:
- `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`

### Start the Streamlit UI

```bash
streamlit run ui/streamlit_app.py
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | Single-turn RAG question answering |
| `POST` | `/chat` | Conversational RAG with memory |
| `POST` | `/clear-chat` | Clears chat session memory |

### Example request

```json
{
  "question": "What are the main responsibilities of the project manager?"
}
```

### Example response

```json
{
  "answer": "The project manager is responsible for planning, coordination, and delivery...",
  "sources": [
    "document.pdf (page 2)",
    "policy.docx (page 1)"
  ],
  "guardrail": {
    "blocked": false,
    "stage": "output",
    "category": "allowed",
    "reason": "Output passed validation.",
    "action": "allow"
  }
}
```

---

## 🛡️ Guardrails Overview

The guardrail layer is integrated into the service flow and checks both **input** and **output**:

- **Input guardrails** detect:
  - prompt injection attempts
  - unsafe instructions
  - empty or oversized inputs
  - basic malicious patterns

- **Output guardrails** detect:
  - empty responses
  - unsafe generated content
  - potentially hallucinated answers not supported by retrieved context

Guardrail status is returned in every `query` and `chat` response through the `guardrail` field.

---

## 🔎 Hybrid Retrieval Overview

The retriever supports two modes:

- **Vector search** for semantic similarity
- **Hybrid search** for combined semantic + keyword retrieval

Hybrid mode is enabled with:

```env
RETRIEVAL_MODE=hybrid
```

This improves performance on queries where exact terms matter in addition to semantic meaning.

---

## 📊 Evaluation Pipeline

The project includes an offline evaluation workflow powered by **RAGAS**.

### Supported input formats
- `.json`
- `.csv`

Each sample should include:
- `question`
- `ground_truth`

### Run evaluation

```bash
python scripts/evaluation.py --input data/processed/eval_samples.json --output data/processed/ragas_evaluation_results.csv
```

### Reported metrics
- `faithfulness`
- `context_recall`
- `answer_relevancy`
- `context_precision`

This makes it easier to compare retrieval and prompt changes objectively.

---

## ✅ Testing

Run the full test suite:

```bash
pytest -v
```

Run only guardrail tests:

```bash
pytest tests/test_guardrails.py -v
```

---

## 🧰 Tech Stack

- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Framework:** LangChain
- **Vector Store:** ChromaDB
- **Retrieval:** BM25 + vector search ensemble
- **LLM Providers:** Ollama / OpenAI
- **Evaluation:** RAGAS
- **Validation:** Pydantic
- **Testing:** Pytest / unittest

---

## 📌 Use Cases

- Internal document Q&A
- Knowledge base assistants
- Research copilots
- Enterprise document search
- Safer, evaluation-driven RAG experimentation

---

## 🤝 Future Improvements

- Admin upload interface for documents
- More advanced safety policies and moderation rules
- Better evaluation dashboards and experiment tracking
- Authentication and multi-user session support

---

## 📄 License

This project is for educational and portfolio use unless a separate license is added.
