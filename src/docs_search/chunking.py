"""Split OCR text into overlapping word chunks and build the model input strings."""
from __future__ import annotations


def chunk_text(text: str, words: int = 400, overlap: int = 60) -> list[str]:
    """Chunks of about `words` words, each starting `words - overlap` after the previous one.
    Line breaks are kept inside a chunk (lab tables read better that way). Empty text -> []."""
    if words <= overlap:
        raise ValueError("chunk words must be larger than overlap")
    tokens = (text or "").split()
    if not tokens:
        return []
    if len(tokens) <= words:
        return [" ".join(tokens)]
    out, step, i = [], words - overlap, 0
    while i < len(tokens):
        out.append(" ".join(tokens[i:i + words]))
        if i + words >= len(tokens):
            break
        i += step
    return out


def header(doc: dict) -> str:
    """One line of context put in front of every chunk (title, person, type, treatment, date)."""
    bits = [doc.get("title") or "Untitled"]
    for label, key in (("Person", "person"), ("Type", "record_type"), ("Treatment", "treatment"),
                       ("Doctor", "doctor"), ("Date", "record_date")):
        if doc.get(key):
            bits.append(f"{label}: {doc[key]}")
    return ". ".join(bits) + "."


def doc_chunks(doc: dict, words: int = 400, overlap: int = 60) -> list[str]:
    """Chunk list for a normalised document: the OCR text, plus the AI summary (Paperless notes) as its own chunk."""
    parts = chunk_text(doc.get("content") or "", words, overlap)
    notes = " ".join(n for n in (doc.get("notes") or []) if n)
    if notes.strip():
        parts += chunk_text("Summary: " + notes, words, overlap)
    if not parts:  # scanned file with no text yet: still findable by its title and fields
        parts = [""]
    return parts


def model_input(doc: dict, chunk: str) -> str:
    """The document-side string for the embedding model (title prefix per the model card)."""
    return f"title: {doc.get('title') or 'none'} | text: {header(doc)} {chunk}".strip()


def fts_body(doc: dict, chunk: str) -> str:
    return f"{header(doc)} {chunk}".strip()
