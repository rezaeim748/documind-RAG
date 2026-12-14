import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS query_logs (
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    citation_count INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    id TEXT PRIMARY KEY,
                    retrieval_mode TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    total_cases INTEGER NOT NULL,
                    recall_at_k REAL NOT NULL,
                    mrr REAL NOT NULL,
                    avg_keyword_coverage REAL NOT NULL,
                    citation_grounding_rate REAL NOT NULL,
                    avg_latency_ms REAL NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def insert_document(
        self, title: str, filename: str, source_type: str, content: str, chunks: list[str]
    ) -> dict[str, Any]:
        doc_id = str(uuid.uuid4())
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (id, title, filename, source_type, content, char_count, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, title, filename, source_type, content, len(content), len(chunks), now),
            )
            conn.executemany(
                "INSERT INTO chunks (id, document_id, chunk_index, content) VALUES (?, ?, ?, ?)",
                [(str(uuid.uuid4()), doc_id, idx, text) for idx, text in enumerate(chunks)],
            )
        return {
            "id": doc_id,
            "title": title,
            "filename": filename,
            "source_type": source_type,
            "char_count": len(content),
            "chunk_count": len(chunks),
            "created_at": now,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, filename, source_type, char_count, chunk_count, created_at
                FROM documents ORDER BY created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def get_all_chunks(self, document_ids: list[str] | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.document_id, c.chunk_index, c.content, d.title AS document_title
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.document_id IN ({placeholders})
                    ORDER BY d.created_at DESC, c.chunk_index ASC
                    """,
                    document_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.id, c.document_id, c.chunk_index, c.content, d.title AS document_title
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    ORDER BY d.created_at DESC, c.chunk_index ASC
                    """
                ).fetchall()
            return [dict(r) for r in rows]

    def log_query(
        self,
        question: str,
        answer: str,
        retrieval_mode: str,
        provider: str,
        citation_count: int,
        latency_ms: float,
    ) -> str:
        qid = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_logs (id, question, answer, retrieval_mode, provider, citation_count, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (qid, question, answer, retrieval_mode, provider, citation_count, latency_ms, utc_now()),
            )
        return qid

    def list_query_logs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, question, retrieval_mode, provider, citation_count, latency_ms, created_at
                FROM query_logs ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_eval_run(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    id, retrieval_mode, top_k, total_cases, recall_at_k, mrr,
                    avg_keyword_coverage, citation_grounding_rate, avg_latency_ms,
                    results_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["run_id"],
                    payload["retrieval_mode"],
                    payload["top_k"],
                    payload["total_cases"],
                    payload["recall_at_k"],
                    payload["mrr"],
                    payload["avg_keyword_coverage"],
                    payload["citation_grounding_rate"],
                    payload["avg_latency_ms"],
                    json.dumps(payload["results"]),
                    payload["created_at"],
                ),
            )

    def list_eval_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["run_id"] = d.pop("id")
                d["results"] = json.loads(d.pop("results_json"))
                out.append(d)
            return out
