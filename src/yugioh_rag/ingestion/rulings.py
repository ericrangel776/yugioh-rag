"""Turn saved Yugipedia 'Card Rulings:' pages into clean-text chunks."""

import json
import logging
import re
from pathlib import Path

import mwparserfromhell
from mwparserfromhell.wikicode import Wikicode

from yugioh_rag.ingestion.chunking import DEFAULT_MAX_CHARS, split_text
from yugioh_rag.ingestion.models import Chunk, slugify

logger = logging.getLogger(__name__)

LICENSE = "CC BY-SA 4.0 (Yugipedia)"
_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")


def _strip(code: str | Wikicode) -> str:
    text = mwparserfromhell.parse(str(code)).strip_code(normalize=True, collapse=True)
    return re.sub(r"\s+", " ", text).strip()


def _render_templates(code: Wikicode) -> None:
    """Turn {{Ruling|Q=..|A=..}} into a list line; drop every other template."""
    for template in code.filter_templates(recursive=False):
        name = str(template.name).strip().lower()
        if name == "ruling":
            parts = []
            for key, label in (("Q", "Q: "), ("A", "A: ")):
                if template.has(key):
                    value = _strip(template.get(key).value)
                    if value:
                        parts.append(label + value)
            line = " ".join(parts)
            code.replace(template, f"\n* {line}\n" if line else "")
        else:
            code.remove(template)


def clean_wikitext(wikitext: str) -> str:
    """Convert rulings wikitext to plain text, one '- ' line per ruling."""
    code = mwparserfromhell.parse(wikitext)
    for tag in code.filter_tags(recursive=True):
        if str(tag.tag).strip().lower() in ("ref", "references"):
            try:
                code.remove(tag)
            except ValueError:
                pass  # already removed together with an enclosing tag
    _render_templates(code)

    # Each section is [heading, line, line, ...]; the first one has no heading.
    sections: list[list[str]] = [[""]]
    for raw in str(code).splitlines():
        line = raw.strip()
        heading = _HEADING.match(line)
        if heading:
            sections.append([_strip(heading.group(2))])
            continue
        marker = re.match(r"^[*#:;]+\s*", line)
        text = _strip(line[marker.end() :] if marker else line)
        if text:
            sections[-1].append(f"- {text}" if marker else text)

    # Drop sections with no content (e.g. a trailing "References" heading).
    blocks = ["\n".join(([title] if title else []) + lines) for title, *lines in sections if lines]
    return "\n\n".join(blocks)


def ruling_file_chunks(path: Path) -> list[Chunk]:
    """Chunks for one cached rulings file. Raises ValueError if the file is malformed."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not isinstance(record.get("card"), str):
        raise ValueError(f"{path} is not a rulings record")
    if record.get("missing"):
        return []
    card = record["card"]
    body = clean_wikitext(str(record.get("wikitext") or ""))
    if not body:
        return []
    prefix = f"Rulings for {card}:\n"
    metadata = {"card_name": card, "url": str(record.get("url", "")), "license": LICENSE}
    if record.get("fetched_at"):
        # When this snapshot of the rulings page was downloaded, so answers can be dated.
        metadata["fetched_at"] = str(record["fetched_at"])
    slug = slugify(card)
    return [
        Chunk(
            id=f"card_rulings:{slug}:{i}",
            source="card_rulings",
            title=card,
            text=prefix + piece,
            metadata=dict(metadata),
        )
        for i, piece in enumerate(split_text(body, DEFAULT_MAX_CHARS - len(prefix)))
    ]


def rulings_chunks(rulings_dir: Path, skipped: list[str] | None = None) -> list[Chunk]:
    """Chunks for every cached rulings file, in filename order.

    Malformed files are logged and skipped; their paths are appended to `skipped`.
    """
    chunks: list[Chunk] = []
    for path in sorted(rulings_dir.glob("*.json")):
        try:
            chunks.extend(ruling_file_chunks(path))
        except (ValueError, UnicodeDecodeError) as exc:
            logger.warning("Skipping malformed rulings file %s: %s", path, exc)
            if skipped is not None:
                skipped.append(str(path))
    return chunks
