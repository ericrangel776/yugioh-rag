"""Text embeddings. The only module that imports fastembed, so the model can be swapped."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from fastembed import TextEmbedding


class EmbedderError(Exception):
    """The embedding model could not be loaded (unknown name, no network on first download)."""


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """fastembed-backed Embedder. The model is loaded on first use, not at construction."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: TextEmbedding | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load(self) -> TextEmbedding:
        if self._model is None:
            try:
                self._model = TextEmbedding(self._model_name, cache_dir=str(self._cache_dir))
            except Exception as exc:
                raise EmbedderError(
                    f"could not load embedding model {self._model_name!r}: {exc}"
                ) from exc
        return self._model

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        return [[float(x) for x in vec] for vec in model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        vectors = list(model.query_embed(text))
        return [float(x) for x in vectors[0]]
