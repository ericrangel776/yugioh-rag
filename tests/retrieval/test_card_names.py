import pytest

from yugioh_rag.retrieval.card_aliases import CARD_ALIASES
from yugioh_rag.retrieval.card_names import CardNameIndex, normalize_name

TITLES = [
    "Mirror Force",
    "Mirror Force Launcher",
    "Called by the Grave",
    "Call of the Grave",
    'Maxx "C"',
    "7",
    "7 Completed",
    "Raigeki",
    "Fiendsmith's Agnumday",
    "???",
]


@pytest.fixture
def index() -> CardNameIndex:
    return CardNameIndex(TITLES)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Maxx "C"', "maxx c"),
        ('"A Case for K9"', "a case for k9"),
        ("Ash Blossom & Joyous Spring", "ash blossom joyous spring"),
        ("Fiendsmith’s Agnumday", "fiendsmith s agnumday"),
        ("  ???  ", ""),
    ],
)
def test_normalize_name(text: str, expected: str) -> None:
    assert normalize_name(text) == expected


def test_longest_name_wins(index: CardNameIndex) -> None:
    assert index.match("When can Mirror Force be activated?") == ["mirror force"]
    assert index.match("Is Mirror Force Launcher a Trap?") == ["mirror force launcher"]


def test_matches_are_case_insensitive_and_in_question_order(index: CardNameIndex) -> None:
    question = 'If I chain CALLED BY THE GRAVE to Maxx "C", does my opponent draw?'
    assert index.match(question) == ["called by the grave", "maxx c"]


def test_repeated_name_is_returned_once(index: CardNameIndex) -> None:
    assert index.match("Raigeki or Raigeki?") == ["raigeki"]


def test_whole_words_only(index: CardNameIndex) -> None:
    assert index.match("How many Raigekis are there?") == []


def test_curly_apostrophe_matches(index: CardNameIndex) -> None:
    assert index.match("What does Fiendsmith’s Agnumday do?") == ["fiendsmith s agnumday"]


@pytest.mark.parametrize(
    "question",
    ["Can I Tribute Summon a Level 7 monster?", "I have 7 cards in hand."],
)
def test_unquoted_digit_name_does_not_match(index: CardNameIndex, question: str) -> None:
    assert index.match(question) == []


@pytest.mark.parametrize(
    "question",
    ['With three "7" cards, can I draw 9?', "With three “7” cards, can I draw 9?"],
)
def test_quoted_digit_name_matches(index: CardNameIndex, question: str) -> None:
    assert index.match(question) == ["7"]


def test_longer_name_starting_with_digit_needs_no_quotes(index: CardNameIndex) -> None:
    assert index.match("If I equip 7 Completed to a Link Monster?") == ["7 completed"]


def test_short_name_needs_quotes() -> None:
    index = CardNameIndex(["Ra"])
    assert index.match("Is Ra a god?") == []
    assert index.match('Is "Ra" a god?') == ["ra"]


@pytest.mark.parametrize("question", ["", "   ", "What is the best pizza in Chicago?"])
def test_no_names(index: CardNameIndex, question: str) -> None:
    assert index.match(question) == []


def test_blank_titles_are_ignored() -> None:
    assert CardNameIndex(["???", ""]).match("??? what") == []


# --- nicknames (aliases) ---

ALIASES = {
    "Called by": "Called by the Grave",
    "Maxx": 'Maxx "C"',
    "Mirror Force": "Raigeki",  # a real title: the title wins
    "Nib": "Nibiru, the Primal Being",  # target not indexed
    "Ra": "Raigeki",  # short: needs quotes, like a short title
}


@pytest.fixture
def aliased() -> CardNameIndex:
    return CardNameIndex(TITLES, ALIASES)


def test_alias_resolves_to_its_card(aliased: CardNameIndex) -> None:
    assert aliased.match("Can I chain Called by to it?") == ["called by the grave"]


def test_alias_matching_is_case_insensitive(aliased: CardNameIndex) -> None:
    assert aliased.match("Does MAXX draw for my opponent?") == ["maxx c"]


def test_full_title_beats_its_alias(aliased: CardNameIndex) -> None:
    assert aliased.match("Called by the Grave on Maxx") == ["called by the grave", "maxx c"]


def test_alias_and_full_title_give_one_entry(aliased: CardNameIndex) -> None:
    assert aliased.match('Maxx or Maxx "C"?') == ["maxx c"]


def test_alias_equal_to_a_real_title_is_ignored(aliased: CardNameIndex) -> None:
    assert aliased.match("When can Mirror Force be activated?") == ["mirror force"]


def test_alias_whose_card_is_not_indexed_is_ignored(aliased: CardNameIndex) -> None:
    assert aliased.match("Does Nib target?") == []


def test_short_alias_needs_quotes(aliased: CardNameIndex) -> None:
    assert aliased.match("Is Ra a god?") == []
    assert aliased.match('Is "Ra" a god?') == ["raigeki"]


def test_shipped_aliases_are_distinct_and_long_enough() -> None:
    keys = [normalize_name(alias) for alias in CARD_ALIASES]
    assert all(len(key.replace(" ", "")) >= 3 for key in keys)
    assert len(set(keys)) == len(keys)
    assert all(normalize_name(title) for title in CARD_ALIASES.values())


# --- one-word titles that are everyday words ---

COMMON = ["next", "appropriate", "return"]


@pytest.fixture
def worded() -> CardNameIndex:
    return CardNameIndex([*TITLES, "NEXT", "Appropriate", "CONTAIN!"], common_words=COMMON)


def test_everyday_word_in_lowercase_is_not_a_card(worded: CardNameIndex) -> None:
    assert worded.match("Can they use it during their next turn?") == []


def test_everyday_word_in_other_case_is_not_a_card(worded: CardNameIndex) -> None:
    assert worded.match("Next, can I attack?") == []


def test_everyday_word_in_title_case_is_the_card(worded: CardNameIndex) -> None:
    assert worded.match("Can NEXT be chained to?") == ["next"]
    assert worded.match("Can my opponent activate a face-down Appropriate?") == ["appropriate"]


def test_everyday_word_in_quotes_is_the_card(worded: CardNameIndex) -> None:
    assert worded.match('What does "next" do?') == ["next"]


def test_title_punctuation_is_ignored_for_case() -> None:
    common = CardNameIndex(["CONTAIN!"], common_words=["contain"])
    assert common.match("Does CONTAIN negate it?") == ["contain"]
    assert common.match("Cards that contain a name") == []


def test_other_one_word_titles_stay_case_insensitive(worded: CardNameIndex) -> None:
    assert worded.match("which monsters does raigeki destroy?") == ["raigeki"]


def test_multi_word_titles_ignore_common_words() -> None:
    index = CardNameIndex(["Mirror Force"], common_words=["mirror", "force"])
    assert index.match("when can mirror force be activated?") == ["mirror force"]


def test_no_common_words_keeps_case_insensitive_matching() -> None:
    assert CardNameIndex(["NEXT"]).match("during their next turn") == ["next"]
