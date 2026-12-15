import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from .chunking import chunk_text, extract_text_from_upload
from .config import settings
from .database import Database
from .evaluator import run_evaluation
from .generator import generate_grounded_answer
from .retrieval import retrieve_chunks
from .schemas import (
    CitationOut,
    DocumentOut,
    EvalCase,
    EvalRunResponse,
    QueryLogOut,
    QueryRequest,
    QueryResponse,
    TextIngestRequest,
)

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def create_app(db_path: str | None = None, seed_samples: bool = True) -> FastAPI:
    db = Database(db_path or settings.db_path)

    def _seed_if_empty() -> None:
        if not seed_samples or db.list_documents():
            return
        if not SAMPLE_DOCS_DIR.exists():
            return
        for md_file in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
            content = md_file.read_text(encoding="utf-8").strip()
            if not content:
                continue
            first_line = content.splitlines()[0].lstrip("# ").strip()
            title = first_line or md_file.stem.replace("_", " ").title()
            chunks = chunk_text(content, settings.chunk_size, settings.chunk_overlap)
            db.insert_document(title, md_file.name, "markdown", content, chunks)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _seed_if_empty()
        yield

    app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
    app.state.db = db

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "provider": settings.llm_provider,
            "documents": len(db.list_documents()),
        }

    @app.get("/api/documents", response_model=list[DocumentOut])
    def list_documents():
        return db.list_documents()

    @app.post("/api/documents/text", response_model=DocumentOut, status_code=201)
    def ingest_text(payload: TextIngestRequest):
        chunks = chunk_text(payload.content, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise HTTPException(status_code=400, detail="Document produced zero text chunks.")
        return db.insert_document(payload.title, payload.filename, "text", payload.content, chunks)

    @app.post("/api/documents/upload", response_model=DocumentOut, status_code=201)
    async def upload_document(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
    ):
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        filename = file.filename or "document.txt"
        text, source_type = extract_text_from_upload(filename, raw)
        if len(text.strip()) < 10:
            raise HTTPException(status_code=400, detail="Could not extract readable text from file.")
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        doc_title = (title or Path(filename).stem.replace("_", " ").replace("-", " ")).strip()
        return db.insert_document(doc_title, filename, source_type, text, chunks)

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        if not db.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "id": doc_id}

    @app.post("/api/query", response_model=QueryResponse)
    async def query_knowledge_base(payload: QueryRequest):
        t0 = time.perf_counter()
        chunks = db.get_all_chunks(payload.document_ids)
        retrieved = retrieve_chunks(
            payload.question, chunks, top_k=payload.top_k, mode=payload.retrieval_mode
        )
        answer, used_provider, fallback_reason = await generate_grounded_answer(
            payload.question,
            retrieved,
            settings,
            provider_override=payload.llm_provider,
            api_key_override=payload.api_key,
            model_override=payload.model,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        qid = db.log_query(
            question=payload.question,
            answer=answer,
            retrieval_mode=payload.retrieval_mode,
            provider=used_provider,
            citation_count=len(retrieved),
            latency_ms=latency_ms,
        )

        citations = [
            CitationOut(
                rank=idx,
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_title=r.document_title,
                chunk_index=r.chunk_index,
                excerpt=r.content,
                bm25_score=r.bm25_score,
                cosine_score=r.cosine_score,
                rrf_score=r.rrf_score,
            )
            for idx, r in enumerate(retrieved, start=1)
        ]

        return QueryResponse(
            query_id=qid,
            question=payload.question,
            answer=answer,
            provider=used_provider,
            fallback_reason=fallback_reason,
            retrieval_mode=payload.retrieval_mode,
            latency_ms=latency_ms,
            citations=citations,
        )

    @app.get("/api/queries", response_model=list[QueryLogOut])
    def list_queries(limit: int = 25):
        return db.list_query_logs(limit=min(limit, 100))

    @app.post("/api/eval/run", response_model=EvalRunResponse)
    async def trigger_eval(
        retrieval_mode: str = "hybrid",
        top_k: int = 4,
        cases: list[EvalCase] | None = None,
    ):
        if retrieval_mode not in {"hybrid", "bm25", "vector"}:
            raise HTTPException(status_code=400, detail="retrieval_mode must be hybrid, bm25, or vector.")
        eval_cases = cases
        if not eval_cases:
            default_eval = SAMPLE_DOCS_DIR / "eval_dataset.json"
            if not default_eval.exists():
                raise HTTPException(status_code=400, detail="No evaluation cases provided.")
            raw_cases = json.loads(default_eval.read_text(encoding="utf-8"))
            eval_cases = [EvalCase(**c) for c in raw_cases]
        return await run_evaluation(db, eval_cases, settings, retrieval_mode=retrieval_mode, top_k=top_k)

    @app.get("/api/eval/runs", response_model=list[EvalRunResponse])
    def list_eval_runs(limit: int = 10):
        return db.list_eval_runs(limit=min(limit, 50))

    return app


app = create_app()
