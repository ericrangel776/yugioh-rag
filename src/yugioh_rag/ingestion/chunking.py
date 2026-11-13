"""Split long text into chunks along natural boundaries."""

import re

DEFAULT_MAX_CHARS = 1500


def _normalize(text: str) -> str:
    """Collapse spaces/tabs, strip each line, and reduce runs of blank lines to one."""
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _pack(pieces: list[str], sep: str, max_chars: int) -> list[str]:
    """Greedily join pieces with sep while the result stays within max_chars."""
    out: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                out.append(current)
            current = piece
    if current:
        out.append(current)
    return out


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split one oversized paragraph: by lines, then sentence ends, then a hard cut."""
    if len(text) <= max_chars:
        return [text]
    lines = text.split("\n")
    if len(lines) > 1:
        parts = [p for line in lines for p in _split_long(line, max_chars)]
        return _pack(parts, "\n", max_chars)
    sentences = [s for s in re.split(r"(?<=\.) ", text) if s]
    if len(sentences) > 1:
        parts = [p for s in sentences for p in _split_long(s, max_chars)]
        return _pack(parts, " ", max_chars)
    return [text[i : i + max_chars].strip() for i in range(0, len(text), max_chars)]


def split_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split text into pieces of at most max_chars, packing whole paragraphs where possible.

    Returns [] for blank input and never returns empty strings.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    normalized = _normalize(text)
    if not normalized:
        return []
    paragraphs = [p for p in normalized.split("\n\n") if p]
    pieces = [piece for p in paragraphs for piece in _split_long(p, max_chars)]
    return [p for p in _pack(pieces, "\n\n", max_chars) if p]
