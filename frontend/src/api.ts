import type { DocumentItem, EvalRun, LlmProvider, QueryResponse, RetrievalMode } from "./types";

const API_BASE = import.meta.env.VITE_API_BASE || "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; provider: string; documents: number }>("/api/health"),
  listDocuments: () => request<DocumentItem[]>("/api/documents"),
  ingestText: (title: string, content: string) =>
    request<DocumentItem>("/api/documents/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content, filename: `${title.toLowerCase().replace(/\s+/g, "_")}.md` }),
    }),
  uploadFile: (file: File, title?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (title) form.append("title", title);
    return request<DocumentItem>("/api/documents/upload", { method: "POST", body: form });
  },
  deleteDocument: (id: string) =>
    request<{ deleted: boolean }>(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
  query: (
    question: string,
    retrieval_mode: RetrievalMode,
    top_k: number,
    llm_provider?: LlmProvider,
    api_key?: string
  ) =>
    request<QueryResponse>("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        retrieval_mode,
        top_k,
        llm_provider,
        api_key: api_key?.trim() || undefined,
      }),
    }),
  runEval: (retrieval_mode: RetrievalMode, top_k: number) =>
    request<EvalRun>(`/api/eval/run?retrieval_mode=${retrieval_mode}&top_k=${top_k}`, {
      method: "POST",
    }),
  listEvalRuns: () => request<EvalRun[]>("/api/eval/runs"),
};
