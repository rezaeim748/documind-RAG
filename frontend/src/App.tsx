import { useEffect, useState } from "react";
import { api } from "./api";
import type { DocumentItem, EvalRun, LlmProvider, QueryResponse, RetrievalMode } from "./types";

const SAMPLE_QUESTIONS = [
  "What diagnostic metrics are used to evaluate visual SLAM trajectories?",
  "Why use RabbitMQ and MinIO in a FastAPI backend architecture?",
  "How does Reciprocal Rank Fusion improve RAG retrieval?",
];

export default function App() {
  const [tab, setTab] = useState<"ask" | "docs" | "eval">("ask");
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [provider, setProvider] = useState("extractive");
  const [error, setError] = useState("");

  // Ask state
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [llmProvider, setLlmProvider] = useState<LlmProvider>("extractive");
  const [apiKey, setApiKey] = useState("");
  const [topK, setTopK] = useState(4);
  const [loadingQuery, setLoadingQuery] = useState(false);
  const [answer, setAnswer] = useState<QueryResponse | null>(null);
  const [activeCite, setActiveCite] = useState<number | null>(null);

  // Upload state
  const [noteTitle, setNoteTitle] = useState("");
  const [noteContent, setNoteContent] = useState("");
  const [uploading, setUploading] = useState(false);

  // Eval state
  const [evalRuns, setEvalRuns] = useState<EvalRun[]>([]);
  const [runningEval, setRunningEval] = useState(false);

  async function refresh() {
    try {
      const [h, d, e] = await Promise.all([api.health(), api.listDocuments(), api.listEvalRuns()]);
      setProvider(h.provider);
      if (["extractive", "ollama", "gemini", "groq", "openai"].includes(h.provider)) {
        setLlmProvider(h.provider as LlmProvider);
      }
      setDocs(d);
      setEvalRuns(e);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to backend.");
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  async function handleAsk(customQ?: string) {
    const q = (customQ ?? question).trim();
    if (!q) return;
    setError("");
    setLoadingQuery(true);
    setActiveCite(null);
    try {
      const res = await api.query(q, mode, topK, llmProvider, apiKey);
      setAnswer(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setLoadingQuery(false);
    }
  }

  async function handleFileUpload(file: File | undefined) {
    if (!file) return;
    setError("");
    setUploading(true);
    try {
      await api.uploadFile(file);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleAddNote() {
    if (!noteTitle.trim() || noteContent.trim().length < 10) return;
    setError("");
    setUploading(true);
    try {
      await api.ingestText(noteTitle.trim(), noteContent.trim());
      setNoteTitle("");
      setNoteContent("");
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add document.");
    } finally {
      setUploading(false);
    }
  }

  async function handleRunEval(evalMode: RetrievalMode) {
    setError("");
    setRunningEval(true);
    try {
      await api.runEval(evalMode, 3);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed.");
    } finally {
      setRunningEval(false);
    }
  }

  function renderInline(text: string) {
    const parts = text.split(/(\[\d+\]|\*\*[^*]+\*\*)/g);
    return parts.map((part, idx) => {
      const citeMatch = part.match(/^\[(\d+)\]$/);
      if (citeMatch) {
        const rank = Number(citeMatch[1]);
        return (
          <button
            key={idx}
            type="button"
            className="cite-btn"
            onClick={() => setActiveCite(rank)}
            title={`Highlight source [${rank}]`}
          >
            {rank}
          </button>
        );
      }
      const boldMatch = part.match(/^\*\*([^*]+)\*\*$/);
      if (boldMatch) {
        return <strong key={idx}>{boldMatch[1]}</strong>;
      }
      return <span key={idx}>{part}</span>;
    });
  }

  function renderAnswerWithCitations(text: string) {
    const lines = text
      .replace(/\s+\*\s+/g, "\n* ")
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);

    const blocks: Array<{ type: "p"; text: string } | { type: "ul"; items: string[] }> = [];
    for (const line of lines) {
      const bullet = line.match(/^[-*•]\s+(.+)$/);
      if (bullet) {
        const last = blocks[blocks.length - 1];
        if (last && last.type === "ul") last.items.push(bullet[1]);
        else blocks.push({ type: "ul", items: [bullet[1]] });
      } else {
        blocks.push({ type: "p", text: line });
      }
    }

    return blocks.map((b, i) =>
      b.type === "ul" ? (
        <ul key={i} className="answer-list">
          {b.items.map((item, j) => (
            <li key={j}>{renderInline(item)}</li>
          ))}
        </ul>
      ) : (
        <p key={i} className="answer-para">
          {renderInline(b.text)}
        </p>
      )
    );
  }

  const latestEval = evalRuns[0] ?? null;

  return (
    <div className="layout">
      <header className="header">
        <div>
          <h1>DocuMind</h1>
          <div className="subtitle">
            Hybrid RAG Document Assistant &middot; {docs.length} indexed docs &middot; Mode: <strong>{provider}</strong>
          </div>
        </div>
        <nav className="tabs">
          <button className={`tab ${tab === "ask" ? "active" : ""}`} onClick={() => setTab("ask")}>
            Ask &amp; Citations
          </button>
          <button className={`tab ${tab === "docs" ? "active" : ""}`} onClick={() => setTab("docs")}>
            Documents ({docs.length})
          </button>
          <button className={`tab ${tab === "eval" ? "active" : ""}`} onClick={() => setTab("eval")}>
            Evaluation ({evalRuns.length})
          </button>
        </nav>
      </header>

      {error && <div className="error">{error}</div>}

      {tab === "ask" && (
        <>
          <section className="card">
            <h2>Ask Your Knowledge Base</h2>
            <form
              className="row"
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk();
              }}
            >
              <input
                className="input input-grow"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask a question grounded in your uploaded documents..."
              />
              <select className="select" value={mode} onChange={(e) => setMode(e.target.value as RetrievalMode)}>
                <option value="hybrid">Hybrid (BM25 + Cosine RRF)</option>
                <option value="bm25">BM25 Lexical Only</option>
                <option value="vector">TF-IDF Cosine Only</option>
              </select>
              <select className="select" value={llmProvider} onChange={(e) => setLlmProvider(e.target.value as LlmProvider)}>
                <option value="extractive">Offline Extractive (Free, no key)</option>
                <option value="ollama">Local Ollama (Free, local)</option>
                <option value="gemini">Google Gemini (Free tier)</option>
                <option value="groq">Groq Llama 3.3 (Free tier)</option>
                <option value="openai">OpenAI GPT-4o-mini</option>
              </select>
              <select className="select" value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
                <option value={2}>Top 2</option>
                <option value={4}>Top 4</option>
                <option value={6}>Top 6</option>
              </select>
              <button className="btn btn-primary" type="submit" disabled={loadingQuery}>
                {loadingQuery ? "Searching..." : "Ask"}
              </button>
            </form>
            {(llmProvider === "gemini" || llmProvider === "groq" || llmProvider === "openai") && (
              <div className="row" style={{ marginTop: 10 }}>
                <input
                  type="password"
                  className="input input-grow"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder={`Paste ${llmProvider.toUpperCase()} API key (kept in memory only, or set in backend/.env)`}
                />
              </div>
            )}
            <div className="quick-prompts">
              {SAMPLE_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="chip"
                  onClick={() => {
                    setQuestion(q);
                    handleAsk(q);
                  }}
                >
                  {q}
                </button>
              ))}
            </div>
          </section>

          {answer && (
            <section className="card">
              <h2>Grounded Answer</h2>
              {answer.fallback_reason && (
                <div className="subtitle" style={{ marginBottom: 8, color: "#92400e" }}>
                  Note: {answer.fallback_reason}
                </div>
              )}
              <div className="answer-box">{renderAnswerWithCitations(answer.answer)}</div>
              <div className="meta-strip">
                <span className="pill">Retrieval: {answer.retrieval_mode}</span>
                <span className="pill">Provider: {answer.provider}</span>
                <span className="pill">Latency: {answer.latency_ms} ms</span>
                <span className="pill">Sources: {answer.citations.length}</span>
              </div>

              <h2 style={{ marginTop: 18 }}>Retrieved Sources</h2>
              {answer.citations.map((c) => (
                <div
                  key={c.chunk_id}
                  className={`citation-card ${activeCite === c.rank ? "highlighted" : ""}`}
                >
                  <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
                    <strong>
                      [{c.rank}] {c.document_title} (chunk #{c.chunk_index})
                    </strong>
                    <div className="row" style={{ gap: 6 }}>
                      <span className="pill">BM25: {c.bm25_score}</span>
                      <span className="pill">Cosine: {c.cosine_score}</span>
                      <span className="pill">RRF: {c.rrf_score}</span>
                    </div>
                  </div>
                  <div style={{ color: "var(--muted)", fontSize: 13.5 }}>{c.excerpt}</div>
                </div>
              ))}
            </section>
          )}
        </>
      )}

      {tab === "docs" && (
        <>
          <section className="card">
            <h2>Upload PDF, Markdown, or Text File</h2>
            <div className="row">
              <input
                type="file"
                accept=".pdf,.md,.markdown,.txt"
                disabled={uploading}
                onChange={(e) => handleFileUpload(e.target.files?.[0])}
              />
              {uploading && <span className="subtitle">Indexing...</span>}
            </div>
          </section>

          <section className="card">
            <h2>Or Paste a New Note</h2>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <input
                className="input"
                placeholder="Document title"
                value={noteTitle}
                onChange={(e) => setNoteTitle(e.target.value)}
              />
              <textarea
                className="textarea"
                rows={4}
                placeholder="Paste technical notes, architecture specs, or documentation..."
                value={noteContent}
                onChange={(e) => setNoteContent(e.target.value)}
              />
              <div>
                <button className="btn btn-primary" disabled={uploading} onClick={handleAddNote}>
                  Index Note
                </button>
              </div>
            </div>
          </section>

          <section className="card">
            <h2>Indexed Documents ({docs.length})</h2>
            <table className="table">
              <thead>
                <tr>
                  <th>Title</th>
                  <th>File</th>
                  <th>Type</th>
                  <th>Chunks</th>
                  <th>Chars</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {docs.map((d) => (
                  <tr key={d.id}>
                    <td><strong>{d.title}</strong></td>
                    <td>{d.filename}</td>
                    <td><span className="pill">{d.source_type}</span></td>
                    <td>{d.chunk_count}</td>
                    <td>{d.char_count}</td>
                    <td>
                      <button
                        className="btn btn-danger"
                        onClick={async () => {
                          await api.deleteDocument(d.id);
                          await refresh();
                        }}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}

      {tab === "eval" && (
        <section className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <h2 style={{ margin: 0 }}>Automated RAG Evaluation Harness</h2>
            <div className="row">
              <button className="btn btn-primary" disabled={runningEval} onClick={() => handleRunEval("hybrid")}>
                {runningEval ? "Running..." : "Run Hybrid Eval"}
              </button>
              <button className="btn btn-secondary" disabled={runningEval} onClick={() => handleRunEval("bm25")}>
                Run BM25 Eval
              </button>
              <button className="btn btn-secondary" disabled={runningEval} onClick={() => handleRunEval("vector")}>
                Run Vector Eval
              </button>
            </div>
          </div>

          {!latestEval ? (
            <p className="subtitle">Click a benchmark button above to evaluate Recall@3, MRR, citation grounding, and latency across the labeled dataset.</p>
          ) : (
            <>
              <div className="kpi-grid">
                <div className="kpi">
                  <div className="kpi-label">Mode / Top-K</div>
                  <div className="kpi-value">{latestEval.retrieval_mode} @{latestEval.top_k}</div>
                </div>
                <div className="kpi">
                  <div className="kpi-label">Recall@{latestEval.top_k}</div>
                  <div className="kpi-value">{Math.round(latestEval.recall_at_k * 100)}%</div>
                </div>
                <div className="kpi">
                  <div className="kpi-label">MRR</div>
                  <div className="kpi-value">{latestEval.mrr.toFixed(3)}</div>
                </div>
                <div className="kpi">
                  <div className="kpi-label">Citation Grounding</div>
                  <div className="kpi-value">{Math.round(latestEval.citation_grounding_rate * 100)}%</div>
                </div>
                <div className="kpi">
                  <div className="kpi-label">Avg Latency</div>
                  <div className="kpi-value">{latestEval.avg_latency_ms} ms</div>
                </div>
              </div>

              <table className="table">
                <thead>
                  <tr>
                    <th>Question</th>
                    <th>Expected Doc</th>
                    <th>Top Retrieved</th>
                    <th>Hit</th>
                    <th>RR</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {latestEval.results.map((r, i) => (
                    <tr key={i}>
                      <td>{r.question}</td>
                      <td>{r.expected_doc_title}</td>
                      <td>{r.top_retrieved_title}</td>
                      <td>
                        <span className={`pill ${r.hit_at_k ? "pill-ok" : "pill-bad"}`}>
                          {r.hit_at_k ? "HIT" : "MISS"}
                        </span>
                      </td>
                      <td>{r.reciprocal_rank}</td>
                      <td>{r.latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </section>
      )}
    </div>
  );
}
