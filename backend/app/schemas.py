from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    title: str
    filename: str
    source_type: str
    char_count: int
    chunk_count: int
    created_at: str


class TextIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10)
    filename: str = "note.md"


class CitationOut(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    excerpt: str
    bm25_score: float
    cosine_score: float
    rrf_score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    retrieval_mode: str = Field(default="hybrid", pattern="^(hybrid|bm25|vector)$")
    llm_provider: str | None = Field(default=None, pattern="^(extractive|ollama|gemini|groq|openai)$")
    api_key: str | None = None
    model: str | None = None
    document_ids: list[str] | None = None


class QueryResponse(BaseModel):
    query_id: str
    question: str
    answer: str
    provider: str
    fallback_reason: str | None = None
    retrieval_mode: str
    latency_ms: float
    citations: list[CitationOut]


class EvalCase(BaseModel):
    question: str
    expected_doc_title: str
    expected_keywords: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    question: str
    expected_doc_title: str
    hit_at_k: bool
    reciprocal_rank: float
    keyword_coverage: float
    grounded: bool
    latency_ms: float
    top_retrieved_title: str


class EvalRunResponse(BaseModel):
    run_id: str
    retrieval_mode: str
    top_k: int
    total_cases: int
    recall_at_k: float
    mrr: float
    avg_keyword_coverage: float
    citation_grounding_rate: float
    avg_latency_ms: float
    created_at: str
    results: list[EvalCaseResult]


class QueryLogOut(BaseModel):
    id: str
    question: str
    retrieval_mode: str
    provider: str
    citation_count: int
    latency_ms: float
    created_at: str
