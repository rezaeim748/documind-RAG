import io
import re
from pypdf import PdfReader


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Extract clean UTF-8 text from PDF, Markdown, or plain text uploads."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        return text, "pdf"
    if lower.endswith(".md") or lower.endswith(".markdown"):
        return raw_bytes.decode("utf-8", errors="replace").strip(), "markdown"
    return raw_bytes.decode("utf-8", errors="replace").strip(), "text"


def chunk_text(text: str, chunk_size: int = 520, overlap: int = 80) -> list[str]:
    """Split text into overlapping, sentence-aware chunks."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+", para)
        sentences.extend(p.strip() for p in parts if p.strip())

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(sent) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(sent), max(1, chunk_size - overlap)):
                piece = sent[i : i + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap > 0 and len(current) > overlap else ""
            current = f"{tail} {sent}".strip() if tail else sent

    if current:
        chunks.append(current.strip())

    return chunks
