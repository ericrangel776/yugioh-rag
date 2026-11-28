"""Build and read the Chroma index of chunks. Updates are incremental by text hash."""

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.api.types import Metadata
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from yugioh_rag.ingestion.models import SOURCES, Chunk, Source
from yugioh_rag.retrieval.embed import Embedder

log = logging.getLogger(__name__)

COLLECTION = "chunks"
RESERVED_KEYS = ("source", "title", "text_hash")  # added to each chunk's Chroma metadata
MODEL_KEY = "embed_model"  # collection-level metadata


@dataclass
class IndexStats:
    added: int
    updated: int
    deleted: int
    unchanged: int
    rebuilt: bool


class IndexNotFoundError(Exception):
    """No index (Chroma collection) exists yet."""


def open_client(index_dir: Path) -> ClientAPI:
    return chromadb.PersistentClient(
        path=str(index_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )


def load_chunks(path: Path) -> list[Chunk]:
    """Read chunks.jsonl. Raises FileNotFoundError, or ValueError for bad lines / duplicate ids."""
    if not path.is_file():
        raise FileNotFoundError(f"chunks file not found: {path}")
    chunks: list[Chunk] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                chunk = Chunk.from_json(line)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}: line {lineno}: malformed chunk: {exc}") from exc
            if chunk.id in seen:
                raise ValueError(f"{path}: line {lineno}: duplicate chunk id {chunk.id!r}")
            seen.add(chunk.id)
            chunks.append(chunk)
    return chunks


def text_hash(chunk: Chunk) -> str:
    return hashlib.sha1((chunk.title + "\n" + chunk.text).encode("utf-8")).hexdigest()


def _chroma_metadata(chunk: Chunk) -> dict[str, str]:
    return {
        **chunk.metadata,
        "source": chunk.source,
        "title": chunk.title,
        "text_hash": text_hash(chunk),
    }


def _get_collection(client: ClientAPI) -> Collection | None:
    try:
        return client.get_collection(COLLECTION, embedding_function=None)
    except NotFoundError:
        return None


def _create_collection(client: ClientAPI, model_name: str) -> Collection:
    return client.create_collection(
        COLLECTION,
        metadata={MODEL_KEY: model_name},
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def _existing_hashes(collection: Collection, page: int) -> dict[str, str]:
    hashes: dict[str, str] = {}
    offset = 0
    while True:
        got = collection.get(include=["metadatas"], limit=page, offset=offset)
        metadatas = got["metadatas"] or []
        for item_id, meta in zip(got["ids"], metadatas, strict=True):
            hashes[item_id] = str((meta or {}).get("text_hash", ""))
        if len(got["ids"]) < page:
            return hashes
        offset += page


def build_index(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    index_dir: Path,
    *,
    rebuild: bool = False,
    batch_size: int = 256,
) -> IndexStats:
    """Sync the index with `chunks`: embed new/changed chunks, delete removed ones."""
    if not chunks:
        raise ValueError("no chunks to index")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    # Validate everything before touching the index, so bad input writes nothing.
    ids: set[str] = set()
    for chunk in chunks:
        if chunk.id in ids:
            raise ValueError(f"duplicate chunk id {chunk.id!r}")
        ids.add(chunk.id)
        used = [key for key in RESERVED_KEYS if key in chunk.metadata]
        if used:
            raise ValueError(f"chunk {chunk.id!r} metadata uses reserved key(s): {used}")

    client = open_client(index_dir)
    batch = min(batch_size, client.get_max_batch_size())
    collection = _get_collection(client)
    rebuilt = False
    if collection is not None:
        stored_model = (collection.metadata or {}).get(MODEL_KEY)
        if rebuild or stored_model != embedder.model_name:
            if rebuild:
                log.info("Rebuilding index (--rebuild)")
            else:
                log.info(
                    "Rebuilding index: model changed %r -> %r", stored_model, embedder.model_name
                )
            client.delete_collection(COLLECTION)
            collection = None
            rebuilt = True
    if collection is None:
        collection = _create_collection(client, embedder.model_name)

    existing = _existing_hashes(collection, batch)
    to_write: list[Chunk] = []
    added = updated = unchanged = 0
    for chunk in chunks:
        old = existing.get(chunk.id)
        if old is None:
            added += 1
            to_write.append(chunk)
        elif old != text_hash(chunk):
            updated += 1
            to_write.append(chunk)
        else:
            unchanged += 1
    removed = [item_id for item_id in existing if item_id not in ids]

    for start in range(0, len(to_write), batch):
        part = to_write[start : start + batch]
        embeddings = embedder.embed_passages([c.text for c in part])
        collection.upsert(
            ids=[c.id for c in part],
            embeddings=cast(list[Sequence[float]], embeddings),
            documents=[c.text for c in part],
            metadatas=cast(list[Metadata], [_chroma_metadata(c) for c in part]),
        )
        log.info("Indexed %d/%d", min(start + batch, len(to_write)), len(to_write))
    for start in range(0, len(removed), batch):
        collection.delete(ids=removed[start : start + batch])

    return IndexStats(
        added=added, updated=updated, deleted=len(removed), unchanged=unchanged, rebuilt=rebuilt
    )


def load_indexed_chunks(index_dir: Path) -> tuple[str, list[Chunk]]:
    """Return (embedding model name, all indexed chunks sorted by id)."""
    if not index_dir.is_dir():
        raise IndexNotFoundError(f"no index at {index_dir}")
    collection = _get_collection(open_client(index_dir))
    if collection is None:
        raise IndexNotFoundError(f"no index at {index_dir}")
    model = str((collection.metadata or {}).get(MODEL_KEY, ""))
    got = collection.get(include=["documents", "metadatas"])
    documents = got["documents"] or []
    metadatas = got["metadatas"] or []
    chunks: list[Chunk] = []
    for item_id, doc, meta in zip(got["ids"], documents, metadatas, strict=True):
        meta = dict(meta or {})
        source = meta.get("source")
        if source not in SOURCES:
            raise ValueError(f"indexed chunk {item_id!r} has unknown source {source!r}")
        title = str(meta.get("title", ""))
        for key in RESERVED_KEYS:
            meta.pop(key, None)
        chunks.append(
            Chunk(
                id=item_id,
                source=cast(Source, source),
                title=title,
                text=doc or "",
                metadata={k: str(v) for k, v in meta.items()},
            )
        )
    chunks.sort(key=lambda c: c.id)
    return model, chunks
