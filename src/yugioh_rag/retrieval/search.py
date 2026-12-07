"""Hybrid search: BM25 keyword ranking + vector ranking, fused with Reciprocal Rank Fusion."""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from yugioh_rag.ingestion.models import SOURCES, Chunk, Source
from yugioh_rag.retrieval.card_aliases import CARD_ALIASES
from yugioh_rag.retrieval.card_names import CardNameIndex, normalize_name
from yugioh_rag.retrieval.embed import Embedder
from yugioh_rag.retrieval.index import COLLECTION, load_indexed_chunks, open_client
from yugioh_rag.retrieval.plain_words import expand_plain_words

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LOWER_WORD_RE = re.compile(r"\b[a-z]+\b")

# Sources whose chunk titles are card names (card-name matching applies to these).
NAMED_SOURCES: tuple[Source, ...] = ("card_text", "card_rulings")

# Hits per source when no k is given. The rulebook gets 5 so SPELL SPEED (#5 after fusion)
# reaches respond-to-counter-trap; see docs/specs/rulebook-k.md.
DEFAULT_PER_SOURCE: Mapping[str, int] = {"rulebook": 5, "card_text": 4, "card_rulings": 4}

# Order of sources in the merged hit list (after named-card hits). RRF scores are per source and
# not comparable across sources, so sources are grouped; see docs/specs/source-order.md.
MERGE_ORDER: tuple[Source, ...] = ("rulebook", "card_rulings", "card_text")
if sorted(MERGE_ORDER) != sorted(SOURCES):
    raise RuntimeError("MERGE_ORDER must list every source exactly once")
_MERGE_RANK = {source: i for i, source in enumerate(MERGE_ORDER)}

# The top rulebook hit may be this much farther than the cutoff: it brings back sections that
# rank first but sit just past 0.30, without letting off-topic questions through; see
# docs/specs/rulebook-cutoff.md.
TOP_RULEBOOK_MARGIN = 0.025

# Small built-in list: common English function words that carry no rules meaning.
# Kept short on purpose; words like "not", "if", "when", "can" matter in rulings.
STOPWORDS = frozenset(
    """a an and are as at be by for from has have i in is it its of on or that the
    this to was were will with""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split into [a-z0-9]+ runs, drop stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def common_words(chunks: Iterable[Chunk]) -> set[str]:
    """All-lowercase words in rulebook and card text.

    A one-word card title among them is also an everyday word ("next"), so it matches only in its
    own case or in quotes (docs/specs/common-word-names.md).
    """
    words: set[str] = set()
    for chunk in chunks:
        if chunk.source in ("rulebook", "card_text"):
            words.update(_LOWER_WORD_RE.findall(chunk.text))
    return words


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """1 - cosine similarity; 1.0 when either vector is all zeros."""
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(math.fsum(x * x for x in a)) * math.sqrt(math.fsum(y * y for y in b))
    if norm == 0:
        return 1.0
    return 1.0 - dot / norm


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(id) = sum over rankings of 1 / (k + rank), rank 1-based."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


class IndexMismatchError(Exception):
    """The index was built with a different embedding model than the one configured."""


class IndexReadError(Exception):
    """The index returned incomplete data, e.g. it changed after the Retriever loaded it."""


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # RRF score
    vector_rank: int | None  # 1-based within its source; None if not in that list
    bm25_rank: int | None
    distance: float | None = None  # cosine distance to the query (1 - cos); None only for fakes
    name_match: bool = False  # the question names this card (see Retriever name_match)


class Retriever:
    """Loads the index once; each search fuses vector and BM25 rankings per source."""

    def __init__(
        self,
        index_dir: Path,
        embedder: Embedder,
        *,
        candidates: int = 50,
        max_distance: float | None = None,
        name_match: bool = False,
        top_rulebook_margin: float = TOP_RULEBOOK_MARGIN,
    ) -> None:
        if candidates < 1:
            raise ValueError("candidates must be at least 1")
        if max_distance is not None and not max_distance > 0:  # also rejects NaN
            raise ValueError("max_distance must be > 0 or None")
        if not top_rulebook_margin >= 0:  # also rejects NaN
            raise ValueError("top_rulebook_margin must be >= 0")
        model, chunks = load_indexed_chunks(index_dir)
        if model != embedder.model_name:
            raise IndexMismatchError(
                f"index built with {model!r}, but the configured model is "
                f"{embedder.model_name!r}; run `yugioh-rag index`"
            )
        self._embedder = embedder
        self._candidates = candidates
        self._max_distance = max_distance
        self._top_rulebook_margin = top_rulebook_margin
        self._collection = open_client(index_dir).get_collection(
            COLLECTION, embedding_function=None
        )
        self._chunks = tuple(chunks)
        self._by_id = {c.id: c for c in chunks}
        self._ids: dict[str, list[str]] = {}
        self._bm25: dict[str, BM25Okapi] = {}
        for source in SOURCES:
            members = [c for c in chunks if c.source == source]
            if not members:
                continue
            self._ids[source] = [c.id for c in members]
            corpus = [tokenize(c.title + " " + c.text) for c in members]
            if any(corpus):  # BM25Okapi divides by the average length
                self._bm25[source] = BM25Okapi(corpus)
        # Card names written in a question -> that card's chunks, per named source.
        self._name_index: CardNameIndex | None = None
        self._named_ids: dict[tuple[str, str], list[str]] = {}
        self._named_tokens: dict[str, list[str]] = {}  # chunk id -> BM25 tokens
        if name_match:
            named = [c for c in chunks if c.source in NAMED_SOURCES]
            self._name_index = CardNameIndex(
                (c.title for c in named), CARD_ALIASES, common_words(chunks)
            )
            for c in named:
                self._named_ids.setdefault((c.source, normalize_name(c.title)), []).append(c.id)
                self._named_tokens[c.id] = tokenize(c.title + " " + c.text)

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Every indexed chunk, in load order."""
        return self._chunks

    @property
    def max_distance(self) -> float | None:
        """Hits farther than this cosine distance are dropped; None = no cutoff.

        The top rulebook hit gets `top_rulebook_margin` more (TOP_RULEBOOK_MARGIN by default).
        """
        return self._max_distance

    @property
    def name_match(self) -> bool:
        """True when a question's named cards replace the other card_text/card_rulings hits."""
        return self._name_index is not None

    def _vector_ranking(
        self, query_vec: list[float], source: str
    ) -> tuple[list[str], dict[str, float]]:
        """Nearest ids for the query in one source, and their cosine distances."""
        n = min(self._candidates, len(self._ids[source]))
        embeddings: list[Sequence[float]] = [query_vec]
        result = self._collection.query(
            query_embeddings=embeddings,
            n_results=n,
            where={"source": source},
            include=["distances"],
        )
        ids = list(result["ids"][0])
        distances = result["distances"]
        if distances is None:
            raise IndexReadError("the index returned no distances")
        return ids, {i: float(d) for i, d in zip(ids, distances[0], strict=True)}

    def _distances_from_embeddings(
        self, query_vec: list[float], ids: Sequence[str]
    ) -> dict[str, float]:
        """Cosine distances for ids outside the vector ranking, from their stored embeddings."""
        if not ids:
            return {}
        result = self._collection.get(ids=list(ids), include=["embeddings"])
        embeddings = result["embeddings"]
        if embeddings is None:
            raise IndexReadError("the index returned no embeddings")
        return {
            str(i): cosine_distance(query_vec, [float(x) for x in emb])
            for i, emb in zip(result["ids"], embeddings, strict=True)
        }

    def _bm25_ranking(self, tokens: list[str], source: str) -> list[str]:
        bm25 = self._bm25.get(source)
        if bm25 is None or not tokens:
            return []
        scores = bm25.get_scores(tokens)
        ids = self._ids[source]
        order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))
        return [ids[i] for i in order[: self._candidates] if float(scores[i]) > 0]

    def _rank_named(
        self,
        query_vec: list[float],
        tokens: list[str],
        named: list[str],
        distance: dict[str, float],
    ) -> list[str]:
        """`named` ordered by RRF of vector distance and BM25, both computed among `named` only.

        Global BM25 favors long chunks that repeat a card's name, which every chunk of that card
        shares; ranking within the card lets the words that tell its chunks apart decide.
        Distances fetched here are added to `distance` for the caller.
        """
        distance.update(
            self._distances_from_embeddings(query_vec, [i for i in named if i not in distance])
        )
        vector = sorted(named, key=lambda i: (distance[i], i))
        keyword: list[str] = []
        corpus = [self._named_tokens[i] for i in named]
        if tokens and any(corpus):  # BM25Okapi divides by the average length
            scores = BM25Okapi(corpus).get_scores(tokens)
            order = sorted(range(len(named)), key=lambda j: (-float(scores[j]), named[j]))
            keyword = [named[j] for j in order if float(scores[j]) > 0]
        local = rrf([vector, keyword])
        return sorted(named, key=lambda i: (-local[i], i))

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[Source] | None = None
    ) -> list[Hit]:
        """Top hits per source; per_source=None uses DEFAULT_PER_SOURCE, an int applies to all.

        Named-card hits come first, then hits are grouped by source (MERGE_ORDER), then sorted
        by RRF score within a source.
        """
        if not query.strip():
            raise ValueError("query must not be blank")
        if per_source is not None and per_source < 1:
            raise ValueError("per_source must be at least 1")
        wanted = [s for s in SOURCES if s in self._ids and (sources is None or s in sources)]
        if not wanted:
            return []
        query_vec = self._embedder.embed_query(query)
        tokens = tokenize(query)
        # The rulebook also sees the game terms for plain phrases ("removed from the game").
        rulebook_query = expand_plain_words(query)
        rulebook_vec, rulebook_tokens = query_vec, tokens
        if rulebook_query != query and "rulebook" in wanted:
            rulebook_vec = self._embedder.embed_query(rulebook_query)
            rulebook_tokens = tokenize(rulebook_query)
        names = self._name_index.match(query) if self._name_index is not None else []
        hits: list[Hit] = []
        for source in wanted:
            k = DEFAULT_PER_SOURCE[source] if per_source is None else per_source
            vec, toks = (
                (rulebook_vec, rulebook_tokens) if source == "rulebook" else (query_vec, tokens)
            )
            vector, distance = self._vector_ranking(vec, source)
            keyword = self._bm25_ranking(toks, source)
            vector_rank = {item_id: r for r, item_id in enumerate(vector, start=1)}
            bm25_rank = {item_id: r for r, item_id in enumerate(keyword, start=1)}
            fused = rrf([vector, keyword])
            named = list(
                dict.fromkeys(i for n in names for i in self._named_ids.get((source, n), []))
            )
            if named:  # only the named cards, chosen by their rank among themselves
                top = self._rank_named(vec, toks, named, distance)[:k]
            else:
                top = sorted(fused, key=lambda i: (-fused[i], i))[:k]
            distance.update(
                self._distances_from_embeddings(vec, [i for i in top if i not in distance])
            )
            # Deleted chunks have no distance; added ones are unknown to this Retriever.
            changed = [i for i in top if i not in distance or i not in self._by_id]
            if changed:
                raise IndexReadError(
                    f"chunks {changed} were added to or removed from the index after it was "
                    "loaded; run `yugioh-rag index` and start again"
                )
            limit = self._max_distance
            is_named = bool(named)
            # Named cards skip the cutoff; no backfill from lower ranks.
            if not is_named and limit is not None:
                # The top rulebook hit gets a small margin (docs/specs/rulebook-cutoff.md).
                margin = self._top_rulebook_margin if source == "rulebook" else 0.0
                top = [
                    i for n, i in enumerate(top) if distance[i] <= limit + (margin if n == 0 else 0)
                ]
            hits.extend(
                Hit(
                    self._by_id[i],
                    fused.get(i, 0.0),
                    vector_rank.get(i),
                    bm25_rank.get(i),
                    distance[i],
                    name_match=is_named,
                )
                for i in top
            )
        hits.sort(
            key=lambda h: (not h.name_match, _MERGE_RANK[h.chunk.source], -h.score, h.chunk.id)
        )
        return hits
