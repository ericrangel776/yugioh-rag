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
# Level-2 sections left out of the chunks, compared lowercased.
DROPPED_SECTIONS = frozenset({"previously official rulings", "references"})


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


def clean_sections(wikitext: str) -> list[tuple[str, str]]:
    """(level-2 heading, plain body) per kept section, in page order.

    Text before the first level-2 heading gets heading "". Deeper headings (=== Q&A Rulings ===)
    stay inside their level-2 section as a plain line, and only when content follows them.
    Sections whose heading is in DROPPED_SECTIONS, with all their sub-sections, are dropped, as
    are sections with no body. Body lines are one '- ' line per ruling.
    """
    code = mwparserfromhell.parse(wikitext)
    for tag in code.filter_tags(recursive=True):
        if str(tag.tag).strip().lower() in ("ref", "references"):
            try:
                code.remove(tag)
            except ValueError:
                pass  # already removed together with an enclosing tag
    _render_templates(code)

    # Each entry is (heading, lines); the first one has no heading.
    sections: list[tuple[str, list[str]]] = [("", [])]
    pending_subheading = ""  # a deeper heading, written only once content follows it
    for raw in str(code).splitlines():
        line = raw.strip()
        heading = _HEADING.match(line)
        if heading:
            title = _strip(heading.group(2))
            if len(heading.group(1)) == 2:
                sections.append((title, []))
                pending_subheading = ""
            else:
                pending_subheading = title
            continue
        marker = re.match(r"^[*#:;]+\s*", line)
        text = _strip(line[marker.end() :] if marker else line)
        if text:
            lines = sections[-1][1]
            if pending_subheading:
                lines.append(pending_subheading)
                pending_subheading = ""
            lines.append(f"- {text}" if marker else text)

    return [
        (title, "\n".join(lines))
        for title, lines in sections
        if lines and title.lower() not in DROPPED_SECTIONS
    ]


def clean_wikitext(wikitext: str) -> str:
    """Convert rulings wikitext to plain text: 'heading\\nbody' blocks joined by blank lines."""
    blocks = [f"{title}\n{body}" if title else body for title, body in clean_sections(wikitext)]
    return "\n\n".join(blocks)


def ruling_file_chunks(path: Path) -> list[Chunk]:
    """Chunks for one cached rulings file. Raises ValueError if the file is malformed."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not isinstance(record.get("card"), str):
        raise ValueError(f"{path} is not a rulings record")
    if record.get("missing"):
        return []
    card = record["card"]
    base = {"card_name": card, "url": str(record.get("url", "")), "license": LICENSE}
    if record.get("fetched_at"):
        # When this snapshot of the rulings page was downloaded, so answers can be dated.
        base["fetched_at"] = str(record["fetched_at"])
    slug = slugify(card)
    chunks: list[Chunk] = []
    for section, body in clean_sections(str(record.get("wikitext") or "")):
        prefix = f"Rulings for {card} ({section}):\n" if section else f"Rulings for {card}:\n"
        # Chroma metadata can't hold None, and "" would be noise, so leave the key out.
        metadata = {**base, "section": section} if section else dict(base)
        for piece in split_text(body, DEFAULT_MAX_CHARS - len(prefix)):
            chunks.append(
                Chunk(
                    id=f"card_rulings:{slug}:{len(chunks)}",
                    source="card_rulings",
                    title=card,
                    text=prefix + piece,
                    metadata=dict(metadata),
                )
            )
    return chunks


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
