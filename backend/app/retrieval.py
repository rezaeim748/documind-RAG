import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "or", "but", "not", "can", "into",
    "what", "which", "who", "how", "when", "where", "why", "do", "does", "did",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9_+.-]*", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    content: str
    bm25_score: float
    cosine_score: float
    rrf_score: float


def retrieve_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 4,
    mode: str = "hybrid",
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """
    Hybrid retrieval combining Okapi BM25 and L2-normalized TF-IDF cosine similarity
    via Reciprocal Rank Fusion (RRF).
    """
    if not chunks:
        return []

    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    doc_tokens = [tokenize(c["content"]) for c in chunks]
    n_docs = len(chunks)
    avg_dl = sum(len(t) for t in doc_tokens) / max(1, n_docs)

    # Document frequencies
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for term in set(toks):
            df[term] += 1

    # 1. Okapi BM25 scores
    k1 = 1.5
    b = 0.75
    bm25_scores: list[float] = []
    for toks in doc_tokens:
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * (tf[term] * (k1 + 1.0)) / max(1e-9, denom)
        bm25_scores.append(score)

    # 2. Sublinear TF-IDF cosine similarity (vector representation)
    def idf_weight(term: str) -> float:
        return math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0

    q_tf = Counter(q_tokens)
    q_vec = {t: (1.0 + math.log(cnt)) * idf_weight(t) for t, cnt in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    cosine_scores: list[float] = []
    for toks in doc_tokens:
        if not toks:
            cosine_scores.append(0.0)
            continue
        d_tf = Counter(toks)
        dot = 0.0
        d_sq = 0.0
        for t, cnt in d_tf.items():
            w = (1.0 + math.log(cnt)) * idf_weight(t)
            d_sq += w * w
            if t in q_vec:
                dot += w * q_vec[t]
        d_norm = math.sqrt(d_sq) or 1.0
        cosine_scores.append(dot / (q_norm * d_norm))

    # 3. Rank lists & Reciprocal Rank Fusion
    bm25_order = sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True)
    cos_order = sorted(range(n_docs), key=lambda i: cosine_scores[i], reverse=True)
    bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
    cos_rank = {idx: rank + 1 for rank, idx in enumerate(cos_order)}

    rrf_scores = []
    for i in range(n_docs):
        if mode == "bm25":
            rrf = bm25_scores[i]
        elif mode == "vector":
            rrf = cosine_scores[i]
        else:
            rrf = (1.0 / (rrf_k + bm25_rank[i])) + (1.0 / (rrf_k + cos_rank[i]))
        rrf_scores.append(rrf)

    # Filter out completely zero-relevance chunks
    ranked_indices = [
        i for i in sorted(range(n_docs), key=lambda idx: rrf_scores[idx], reverse=True)
        if (bm25_scores[i] > 0.0 or cosine_scores[i] > 0.0)
    ][:top_k]

    results: list[RetrievedChunk] = []
    for i in ranked_indices:
        c = chunks[i]
        results.append(
            RetrievedChunk(
                chunk_id=c["id"],
                document_id=c["document_id"],
                document_title=c["document_title"],
                chunk_index=c["chunk_index"],
                content=c["content"],
                bm25_score=round(bm25_scores[i], 4),
                cosine_score=round(cosine_scores[i], 4),
                rrf_score=round(rrf_scores[i], 5),
            )
        )
    return results
