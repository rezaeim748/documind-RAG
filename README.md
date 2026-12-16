# DocuMind — Full-Stack AI Document & Knowledge Assistant

A full-stack Retrieval-Augmented Generation (RAG) web application combining a **Python/FastAPI** backend, **SQLite** persistence, **Hybrid Retrieval (Okapi BM25 + TF-IDF Cosine + Reciprocal Rank Fusion)**, grounded answers with clickable inline citations, an **automated RAG evaluation harness**, and a **React + TypeScript** frontend.

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript UI (Vite)"] -->|REST JSON / Multipart| API["FastAPI Backend"]
    API --> CHUNK["PDF/MD/TXT Chunker"]
    CHUNK --> DB[("SQLite (documents, chunks, query_logs, eval_runs)")]
    API --> RET["Hybrid Retriever (BM25 + Cosine + RRF)"]
    DB --> RET
    RET --> GEN["Grounded Generator (OpenAI / Gemini / Ollama / Extractive)"]
    API --> EVAL["Automated RAG Eval Harness (Recall@k, MRR, Grounding, Latency)"]
```

## Key Features
- **Document ingestion**: Upload PDF, Markdown, or plain-text files (or paste notes) with sentence-aware overlapping chunking and SQL persistence.
- **Hybrid retrieval**: Compares and fuses **Okapi BM25** (lexical) and **sublinear TF-IDF cosine similarity** (vector) via **Reciprocal Rank Fusion (RRF)**, displaying per-chunk scores transparently.
- **Grounded citations**: Inline `[1]`, `[2]` citations link directly to the highlighted source chunks. Runs out-of-the-box in deterministic `extractive` mode with zero API keys, and supports **OpenAI**, **Gemini**, or local **Ollama** via `.env`.
- **Automated evaluation harness**: Benchmarks `hybrid`, `bm25`, and `vector` modes on labeled queries, tracking **Recall@k**, **MRR**, **expected-keyword coverage**, **citation grounding rate**, and **latency (ms)**.
- **Production engineering**: `pytest` unit & API integration tests, `Dockerfile`s + `docker-compose.yml`, and GitHub Actions CI.

## Quickstart (Local)

### 1. Backend (Python 3.11+)
```bash
cd backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -v
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (Node 20+)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (API docs at `http://localhost:8000/docs`).

### 3. Docker Compose
```bash
docker compose up --build
```

## Scope & Limitations
- Uses SQLite and TF-IDF/BM25 by default for zero-dependency reproducibility; switching to PostgreSQL + `pgvector` or dense transformer embeddings is cleanly isolated behind `database.py` and `retrieval.py`.
- Default `extractive` mode guarantees zero hallucination offline; configure `LLM_PROVIDER=openai|gemini|ollama` in `.env` for generative synthesis.
