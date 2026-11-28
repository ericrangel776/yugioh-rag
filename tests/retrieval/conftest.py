import hashlib
import math
import re
from collections.abc import Sequence

import pytest

DIMS = 64


def _hashed_bow(text: str) -> list[float]:
    """Deterministic bag-of-words vector: texts sharing words point the same way."""
    vec = [0.0] * DIMS
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int(hashlib.sha1(word.encode("utf-8")).hexdigest(), 16) % DIMS
        vec[bucket] += 1.0
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        vec[0] = 1.0  # cosine distance needs a non-zero vector
        return vec
    return [x / norm for x in vec]


class FakeEmbedder:
    def __init__(self, model_name: str = "fake-model") -> None:
        self._model_name = model_name
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.passage_calls.append(list(texts))
        return [_hashed_bow(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return _hashed_bow(text)

    @property
    def embedded_count(self) -> int:
        return sum(len(batch) for batch in self.passage_calls)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()
