"""Shared data types for ingestion: the Chunk record and filename slugs."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Literal, cast, get_args

Source = Literal["rulebook", "card_text", "card_rulings"]
SOURCES: tuple[str, ...] = get_args(Source)


@dataclass(frozen=True)
class Chunk:
    """One retrieval-ready piece of text plus where it came from."""

    id: str
    source: Source
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Chunk":
        data = json.loads(line)
        if not isinstance(data, dict):
            raise ValueError("chunk JSON must be an object")
        source = data.get("source")
        if source not in SOURCES:
            raise ValueError(f"unknown chunk source: {source!r}")
        metadata = data.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("chunk metadata must be an object")
        return cls(
            id=str(data["id"]),
            source=cast(Source, source),
            title=str(data["title"]),
            text=str(data["text"]),
            metadata={str(k): str(v) for k, v in metadata.items()},
        )


def slugify(name: str) -> str:
    """Filesystem-safe, stable slug. The hash suffix keeps similar names from colliding."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{base}-{digest}" if base else digest
