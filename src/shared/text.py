"""Text preparation shared by indexing and querying.

Chunking uses a character window with an approximate 4-characters-per-token
ratio. That avoids a tokenizer download at runtime (useful in locked-down
networks) and is accurate enough for sizing chunks well under the embedding
model's 8,191-token input limit.
"""
from __future__ import annotations

import hashlib
import re

_WS = re.compile(r"\s+")
CHARS_PER_TOKEN = 4


def normalize(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip()


def approx_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def embedding_text(doc: dict) -> str:
    """What we embed: the content plus a short header of the most useful metadata.

    Putting title / type / product / region into the embedded text lets a query
    like "UK chargeback rules" match on region and type as well as meaning.
    """
    header = " | ".join(
        x for x in [doc.get("title"), doc.get("docType"), doc.get("productName"), doc.get("region")] if x
    )
    return normalize(f"{header}\n{doc.get('content', '')}")


def chunk_text(text: str, max_tokens: int = 512, overlap: int = 64) -> list[str]:
    """Sliding window over sentences-ish boundaries. Most records here fit in one chunk."""
    if max_tokens <= overlap:
        raise ValueError("max_tokens must be larger than overlap")
    max_chars, overlap_chars = max_tokens * CHARS_PER_TOKEN, overlap * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Prefer to cut at a sentence end or space inside the last 20% of the window.
            cut = max(text.rfind(". ", start + int(max_chars * 0.8), end), text.rfind(" ", start + int(max_chars * 0.8), end))
            if cut > start:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def content_hash(text: str, model: str, dims: int) -> str:
    """Changes when the text OR the embedding model changes, so re-runs only re-embed what's needed."""
    return hashlib.sha256(f"{model}:{dims}:{text}".encode("utf-8")).hexdigest()


def match_text(query: str) -> str:
    """Lowercase, punctuation stripped: so "Why ...?" and "why ..." count as the same question."""
    return normalize(re.sub(r"[^\w\s]", " ", (query or "").lower()))


def cache_key(query: str) -> str:
    return hashlib.sha256(normalize(query).lower().encode("utf-8")).hexdigest()
