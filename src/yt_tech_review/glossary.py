"""Domain glossary loader and automatic term extraction from video metadata."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parent / "data" / "default_glossary.txt"

_TOKEN_RE = re.compile(
    r"\b(?:"
    r"[A-Z][A-Za-z0-9_.\-+/]{1,40}"
    r"|[a-z]+[A-Z][A-Za-z0-9_.\-+/]*"
    r"|[A-Za-z]+\d+(?:[.\-][A-Za-z0-9]+)*"
    r"|[a-z][a-z0-9]*(?:[-./_][a-z0-9]+)+"
    r")\b"
)

_STOPWORDS = {
    "the", "and", "for", "with", "from", "this", "that", "how", "why", "what", "you",
    "your", "are", "was", "were", "not", "but", "into", "over", "under", "about",
    "more", "less", "all", "one", "two", "three", "new", "vs", "see", "here",
}


def load_glossary_file(path: Path | None = None) -> list[str]:
    target = path or DEFAULT_GLOSSARY_PATH
    if not target.exists():
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for raw in target.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key = line.lower()
        if key not in seen:
            seen.add(key)
            terms.append(line)
    return terms


def extract_metadata_terms(
    title: str | None = None,
    channel: str | None = None,
    chapters: list[dict[str, Any]] | None = None,
    description: str | None = None,
    max_terms: int = 80,
) -> list[str]:
    """Extract likely proper nouns, model names, repo slugs, and tech acronyms from video metadata."""
    chunks: list[str] = []
    if title:
        chunks.append(title)
    if channel:
        chunks.append(channel)
    if chapters:
        chunks.extend(str(c.get("title", "")) for c in chapters)
    if description:
        # Take first 4000 chars of description so references / source lists are included
        chunks.append(description[:4000])

    blob = "\n".join(chunks)
    # Strip URLs so host/path noise doesn't pollute glossary
    blob = re.sub(r"https?://\S+", " ", blob)

    found: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.findall(blob):
        tok = match.strip(".,;:!?()[]{}\"'/-")
        if len(tok) < 2 or tok.isdigit():
            continue
        # Skip pure numeric dates/timestamps like 2026-12-26 or 1.5
        if re.fullmatch(r"[\d.\-:/]+", tok):
            continue
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            found.append(tok)
            if len(found) >= max_terms:
                break
    return found


def build_combined_glossary(
    *,
    title: str | None = None,
    channel: str | None = None,
    chapters: list[dict[str, Any]] | None = None,
    description: str | None = None,
    custom_glossary_path: Path | None = None,
    max_total: int = 200,
) -> list[str]:
    """Combine video-specific extracted terms (highest priority) with default/custom glossary."""
    combined: list[str] = []
    seen: set[str] = set()

    sources = [
        extract_metadata_terms(title=title, channel=channel, chapters=chapters, description=description),
        load_glossary_file(custom_glossary_path) if custom_glossary_path else [],
        load_glossary_file(DEFAULT_GLOSSARY_PATH),
    ]
    for group in sources:
        for term in group:
            low = term.lower()
            if low not in seen:
                seen.add(low)
                combined.append(term)
                if len(combined) >= max_total:
                    return combined
    return combined
