"""Turn the saved YGOPRODeck card database into card-text chunks."""

import json
import logging
from pathlib import Path
from typing import Any

from yugioh_rag.ingestion.chunking import split_text
from yugioh_rag.ingestion.models import Chunk, slugify

logger = logging.getLogger(__name__)

CARD_URL = "https://ygoprodeck.com/card/?search={id}"


def _has(card: dict[str, Any], key: str) -> bool:
    return card.get(key) not in (None, "")


def stats_line(card: dict[str, Any]) -> str:
    """Build '<type> | <attribute> | <race> | Level n | Link-n | ATK a / DEF d'.

    Absent parts are omitted; Xyz monsters say 'Rank' instead of 'Level'.
    """
    parts = [str(card[k]) for k in ("type", "attribute", "race") if _has(card, k)]
    if _has(card, "level"):
        label = "Rank" if "xyz" in str(card.get("frameType", "")).lower() else "Level"
        parts.append(f"{label} {card['level']}")
    if _has(card, "linkval"):
        parts.append(f"Link-{card['linkval']}")
    battle = [f"{name} {card[k]}" for k, name in (("atk", "ATK"), ("def", "DEF")) if _has(card, k)]
    if battle:
        parts.append(" / ".join(battle))
    return " | ".join(parts)


def card_text(card: dict[str, Any]) -> str:
    header = "\n".join(line for line in (str(card["name"]), stats_line(card)) if line)
    desc = str(card.get("desc") or "").strip()
    return f"{header}\n\n{desc}" if desc else header


def card_text_chunks(cardinfo_path: Path) -> list[Chunk]:
    """One chunk per card (more if its text exceeds the chunk size).

    Raises FileNotFoundError if the file is missing and ValueError if it is malformed.
    """
    data = json.loads(cardinfo_path.read_text(encoding="utf-8"))
    cards = data.get("data") if isinstance(data, dict) else None
    if not isinstance(cards, list):
        raise ValueError(f"{cardinfo_path} has no 'data' list")

    chunks: list[Chunk] = []
    for card in cards:
        if not isinstance(card, dict) or not _has(card, "name"):
            logger.warning("Skipping card without a name: %r", card)
            continue
        name = str(card["name"])
        metadata = {
            "card_id": str(card.get("id", "")),
            "card_name": name,
            "card_type": str(card.get("type", "")),
            "url": CARD_URL.format(id=card.get("id", "")),
        }
        slug = slugify(name)
        for i, piece in enumerate(split_text(card_text(card))):
            chunks.append(
                Chunk(
                    id=f"card_text:{slug}:{i}",
                    source="card_text",
                    title=name,
                    text=piece,
                    metadata=dict(metadata),
                )
            )
    return chunks
