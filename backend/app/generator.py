import re
import httpx
from .config import Settings
from .retrieval import RetrievedChunk, tokenize


def _build_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    context_blocks = []
    for idx, r in enumerate(retrieved, start=1):
        context_blocks.append(f"[{idx}] ({r.document_title}, chunk {r.chunk_index}):\n{r.content}")
    context = "\n\n".join(context_blocks)
    return (
        "You are a precise technical assistant. Answer the question using ONLY the provided context snippets. "
        "Cite every factual claim inline using bracketed numbers like [1] or [2]. "
        "If the context does not contain enough information, explicitly say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nGrounded Answer:"
    )


def _extractive_grounded_answer(question: str, retrieved: list[RetrievedChunk]) -> str:
    """
    Deterministic, zero-hallucination extractive synthesizer.
    Selects the highest-overlap sentences across retrieved chunks and attaches exact [rank] citations.
    """
    if not retrieved:
        return "No relevant passages were found in the indexed documents for this question."

    q_terms = set(tokenize(question))
    scored_sentences: list[tuple[float, int, str]] = []

    for rank, chunk in enumerate(retrieved, start=1):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.content) if len(s.strip()) > 20]
        if not sentences:
            sentences = [chunk.content.strip()]
        for sent in sentences:
            s_terms = set(tokenize(sent))
            overlap = len(q_terms & s_terms)
            density = overlap / max(1, len(q_terms))
            rank_bonus = 1.0 / (rank + 0.5)
            score = density * 2.0 + rank_bonus
            scored_sentences.append((score, rank, sent))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)

    chosen: list[str] = []
    seen_texts: set[str] = set()
    for _, rank, sent in scored_sentences:
        norm = sent.lower()
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        cleaned = sent.rstrip(".")
        chosen.append(f"{cleaned} [{rank}].")
        if len(chosen) >= 3:
            break

    return " ".join(chosen)


async def generate_grounded_answer(
    question: str,
    retrieved: list[RetrievedChunk],
    settings: Settings,
    provider_override: str | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
) -> tuple[str, str, str | None]:
    """
    Generate a grounded answer using the selected LLM provider (ollama, gemini, groq, openai),
    gracefully falling back to deterministic extractive mode with an explicit reason if unavailable.
    """
    if not retrieved:
        return "No relevant passages were found in the indexed documents for this question.", "extractive", None

    provider = (provider_override or settings.llm_provider).lower().strip()
    if provider == "extractive":
        return _extractive_grounded_answer(question, retrieved), "extractive", None

    prompt = _build_prompt(question, retrieved)

    try:
        if provider == "ollama":
            model = (model_override or settings.ollama_model).strip()
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                    json={"model": model, "prompt": prompt, "stream": False},
                )
                resp.raise_for_status()
                text = resp.json().get("response", "").strip()
                if text:
                    return text, f"ollama:{model}", None
            return _extractive_grounded_answer(question, retrieved), "extractive", "Ollama returned an empty response."

        if provider == "gemini":
            key = (api_key_override or settings.gemini_api_key).strip()
            if not key:
                return _extractive_grounded_answer(question, retrieved), "extractive", "No Gemini API key configured (fell back to extractive)."
            model = (model_override or settings.gemini_model).strip()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                return text, f"gemini:{model}", None

        if provider == "groq":
            key = (api_key_override or settings.groq_api_key).strip()
            if not key:
                return _extractive_grounded_answer(question, retrieved), "extractive", "No Groq API key configured (fell back to extractive)."
            model = (model_override or settings.groq_model).strip()
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()
                return text, f"groq:{model}", None

        if provider == "openai":
            key = (api_key_override or settings.openai_api_key).strip()
            if not key:
                return _extractive_grounded_answer(question, retrieved), "extractive", "No OpenAI API key configured (fell back to extractive)."
            model = (model_override or settings.openai_model).strip()
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()
                return text, f"openai:{model}", None
    except Exception as exc:
        reason = f"{provider} unavailable ({type(exc).__name__}); fell back to offline extractive mode."
        return _extractive_grounded_answer(question, retrieved), "extractive", reason

    return _extractive_grounded_answer(question, retrieved), "extractive", None
