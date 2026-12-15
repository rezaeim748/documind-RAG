import re
import time
import uuid
from typing import Any
from .config import Settings
from .database import Database, utc_now
from .generator import generate_grounded_answer
from .retrieval import retrieve_chunks
from .schemas import EvalCase


async def run_evaluation(
    db: Database,
    cases: list[EvalCase],
    settings: Settings,
    retrieval_mode: str = "hybrid",
    top_k: int = 4,
) -> dict[str, Any]:
    """
    Run an automated RAG benchmark over labeled EvalCase queries.
    Measures Recall@k, MRR, expected-keyword coverage, inline citation grounding rate, and latency.
    """
    chunks = db.get_all_chunks()
    results = []

    for case in cases:
        t0 = time.perf_counter()
        retrieved = retrieve_chunks(case.question, chunks, top_k=top_k, mode=retrieval_mode)
        answer, _, _ = await generate_grounded_answer(case.question, retrieved, settings)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        expected_norm = case.expected_doc_title.strip().lower()
        rr = 0.0
        for rank, item in enumerate(retrieved, start=1):
            if expected_norm in item.document_title.lower():
                rr = 1.0 / rank
                break

        hit = rr > 0.0
        answer_low = answer.lower()
        if case.expected_keywords:
            matched_kw = sum(1 for kw in case.expected_keywords if kw.lower() in answer_low)
            kw_cov = round(matched_kw / len(case.expected_keywords), 3)
        else:
            kw_cov = 1.0 if answer else 0.0

        has_citation = bool(re.search(r"\[\d+\]", answer)) and len(retrieved) > 0

        results.append(
            {
                "question": case.question,
                "expected_doc_title": case.expected_doc_title,
                "hit_at_k": hit,
                "reciprocal_rank": round(rr, 4),
                "keyword_coverage": kw_cov,
                "grounded": has_citation,
                "latency_ms": latency_ms,
                "top_retrieved_title": retrieved[0].document_title if retrieved else "None",
            }
        )

    n = max(1, len(results))
    payload = {
        "run_id": str(uuid.uuid4()),
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "total_cases": len(results),
        "recall_at_k": round(sum(1 for r in results if r["hit_at_k"]) / n, 4),
        "mrr": round(sum(r["reciprocal_rank"] for r in results) / n, 4),
        "avg_keyword_coverage": round(sum(r["keyword_coverage"] for r in results) / n, 4),
        "citation_grounding_rate": round(sum(1 for r in results if r["grounded"]) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 2),
        "created_at": utc_now(),
        "results": results,
    }
    db.save_eval_run(payload)
    return payload
