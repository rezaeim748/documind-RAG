export type RetrievalMode = "hybrid" | "bm25" | "vector";
export type LlmProvider = "extractive" | "ollama" | "gemini" | "groq" | "openai";

export interface DocumentItem {
  id: string;
  title: string;
  filename: string;
  source_type: string;
  char_count: number;
  chunk_count: number;
  created_at: string;
}

export interface Citation {
  rank: number;
  chunk_id: string;
  document_id: string;
  document_title: string;
  chunk_index: number;
  excerpt: string;
  bm25_score: number;
  cosine_score: number;
  rrf_score: number;
}

export interface QueryResponse {
  query_id: string;
  question: string;
  answer: string;
  provider: string;
  fallback_reason?: string | null;
  retrieval_mode: RetrievalMode;
  latency_ms: number;
  citations: Citation[];
}

export interface EvalCaseResult {
  question: string;
  expected_doc_title: string;
  hit_at_k: boolean;
  reciprocal_rank: number;
  keyword_coverage: number;
  grounded: boolean;
  latency_ms: number;
  top_retrieved_title: string;
}

export interface EvalRun {
  run_id: string;
  retrieval_mode: RetrievalMode;
  top_k: number;
  total_cases: number;
  recall_at_k: number;
  mrr: number;
  avg_keyword_coverage: number;
  citation_grounding_rate: number;
  avg_latency_ms: number;
  created_at: string;
  results: EvalCaseResult[];
}
