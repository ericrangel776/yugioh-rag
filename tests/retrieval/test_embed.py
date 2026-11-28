from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from yugioh_rag.retrieval import embed
from yugioh_rag.retrieval.embed import EmbedderError, FastEmbedder


class StubTextEmbedding:
    instances: list["StubTextEmbedding"] = []

    def __init__(self, model_name: str, cache_dir: str | None = None, **kw: Any) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.passages: list[str] = []
        self.queries: list[str] = []
        StubTextEmbedding.instances.append(self)

    def passage_embed(self, texts: Iterable[str]) -> Iterable[np.ndarray]:
        for text in texts:
            self.passages.append(text)
            yield np.array([1.0, 0.5], dtype=np.float32)

    def query_embed(self, query: str) -> Iterable[np.ndarray]:
        self.queries.append(query)
        yield np.array([0.25, 0.75], dtype=np.float32)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> type[StubTextEmbedding]:
    StubTextEmbedding.instances = []
    monkeypatch.setattr(embed, "TextEmbedding", StubTextEmbedding)
    return StubTextEmbedding


def test_model_is_loaded_lazily_with_cache_dir(
    stub: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder = FastEmbedder("BAAI/bge-small-en-v1.5", tmp_path / "models")
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert stub.instances == []
    embedder.embed_query("q")
    embedder.embed_query("q2")
    assert len(stub.instances) == 1
    assert stub.instances[0].model_name == "BAAI/bge-small-en-v1.5"
    assert stub.instances[0].cache_dir == str(tmp_path / "models")


def test_passages_and_queries_use_their_own_methods(
    stub: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder = FastEmbedder("m", tmp_path)
    passages = embedder.embed_passages(["a", "b"])
    query = embedder.embed_query("q")
    model = stub.instances[0]
    assert model.passages == ["a", "b"]
    assert model.queries == ["q"]
    assert passages == [[1.0, 0.5], [1.0, 0.5]]
    assert query == [0.25, 0.75]
    assert all(type(x) is float for vec in passages for x in vec)
    assert all(type(x) is float for x in query)


def test_empty_passages_do_not_load_the_model(
    stub: type[StubTextEmbedding], tmp_path: Path
) -> None:
    assert FastEmbedder("m", tmp_path).embed_passages([]) == []
    assert stub.instances == []


def test_load_error_is_wrapped_with_model_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise ValueError("Model no/such is not supported")

    monkeypatch.setattr(embed, "TextEmbedding", boom)
    embedder = FastEmbedder("no/such", tmp_path)
    with pytest.raises(EmbedderError, match="no/such") as info:
        embedder.embed_query("q")
    assert isinstance(info.value.__cause__, ValueError)
