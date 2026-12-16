from pathlib import Path
from fastapi.testclient import TestClient
from app.chunking import chunk_text
from app.main import create_app
from app.retrieval import retrieve_chunks


def test_chunk_text_respects_size_and_overlap():
    text = "First sentence about Python. Second sentence about FastAPI. Third sentence about Docker and Linux. Fourth sentence about SQL."
    chunks = chunk_text(text, chunk_size=70, overlap=15)
    assert len(chunks) >= 2
    assert all(len(c) <= 90 for c in chunks)


def test_hybrid_retrieval_ranks_relevant_chunk_first():
    chunks = [
        {"id": "1", "document_id": "d1", "document_title": "SLAM", "chunk_index": 0, "content": "ORB-SLAM3 tracks visual features and detects loop closures to reduce drift."},
        {"id": "2", "document_id": "d2", "document_title": "Web", "chunk_index": 0, "content": "FastAPI validates requests with Pydantic and runs behind uvicorn."},
        {"id": "3", "document_id": "d3", "document_title": "SQL", "chunk_index": 0, "content": "PostgreSQL stores relational tables and supports indexed queries."},
    ]
    res = retrieve_chunks("How does ORB-SLAM3 reduce drift?", chunks, top_k=2, mode="hybrid")
    assert len(res) >= 1
    assert res[0].document_title == "SLAM"
    assert res[0].bm25_score > 0
    assert res[0].cosine_score > 0


def test_end_to_end_api_ingest_query_and_eval(tmp_path: Path):
    db_file = str(tmp_path / "test.db")
    app = create_app(db_path=db_file, seed_samples=True)

    with TestClient(app) as client:
        # Health & seeded sample docs
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["documents"] == 3

        # Ingest custom document
        created = client.post(
            "/api/documents/text",
            json={
                "title": "Dresden Robotics Note",
                "content": "ROS 2 nodes communicate over DDS topics on Ubuntu Linux. Automated pytest suites verify sensor message schemas.",
                "filename": "robotics.md",
            },
        )
        assert created.status_code == 201
        doc_id = created.json()["id"]

        # Query grounded answer with citations
        q = client.post(
            "/api/query",
            json={"question": "How do ROS 2 nodes communicate on Linux?", "top_k": 3, "retrieval_mode": "hybrid"},
        )
        assert q.status_code == 200
        body = q.json()
        assert "[1]" in body["answer"]
        assert body["citations"][0]["document_title"] == "Dresden Robotics Note"

        # Run automated RAG evaluation benchmark
        ev = client.post("/api/eval/run?retrieval_mode=hybrid&top_k=3")
        assert ev.status_code == 200
        ev_data = ev.json()
        assert ev_data["total_cases"] == 7
        assert ev_data["recall_at_k"] >= 0.85
        assert ev_data["citation_grounding_rate"] == 1.0

        # Query log & document deletion
        logs = client.get("/api/queries")
        assert logs.status_code == 200
        assert len(logs.json()) >= 1

        deleted = client.delete(f"/api/documents/{doc_id}")
        assert deleted.status_code == 200
