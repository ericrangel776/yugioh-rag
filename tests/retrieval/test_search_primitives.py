import pytest

from yugioh_rag.retrieval.search import rrf, tokenize


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("The Damage Step of a Battle") == ["damage", "step", "battle"]


def test_tokenize_keeps_meaningful_short_words() -> None:
    assert tokenize("Can I activate it if not") == ["can", "activate", "if", "not"]


def test_tokenize_splits_on_punctuation_and_non_ascii() -> None:
    assert tokenize('Ash Blossom & Joyous Spring "3-Hump" Lacooda — été') == [
        "ash",
        "blossom",
        "joyous",
        "spring",
        "3",
        "hump",
        "lacooda",
        "t",
    ]


def test_tokenize_only_stopwords_is_empty() -> None:
    assert tokenize("the of and a") == []
    assert tokenize("") == []


def test_rrf_hand_computed_example() -> None:
    scores = rrf([["a", "b", "c"], ["b", "a"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)


def test_rrf_id_in_one_list_only() -> None:
    scores = rrf([["x"], ["y", "z"]])
    assert scores == {
        "x": pytest.approx(1 / 61),
        "y": pytest.approx(1 / 61),
        "z": pytest.approx(1 / 62),
    }


def test_rrf_custom_k() -> None:
    assert rrf([["a"]], k=1) == {"a": pytest.approx(0.5)}


def test_rrf_empty_rankings() -> None:
    assert rrf([]) == {}
    assert rrf([[], []]) == {}
