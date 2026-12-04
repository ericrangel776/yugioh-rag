"""Find card names written in a question, by exact (normalized) title match.

Separate from `evaluation.normalize_title`, which matches eval labels to chunk titles; this
module scans free text for any of the indexed card titles.
"""

import re
from collections.abc import Iterable, Mapping

_WORD_RE = re.compile(r"[a-z0-9]+")
_CASED_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_QUOTES = frozenset('"“”')
_MIN_UNQUOTED_CHARS = 3


def normalize_name(text: str) -> str:
    """Lowercase; every run of non-alphanumeric characters becomes one space."""
    return " ".join(_WORD_RE.findall(text.lower().replace("’", "'")))


def _needs_quotes(name: str) -> bool:
    """Digit-only or very short names ("7") match only when quoted in the question."""
    compact = name.replace(" ", "")
    return compact.isdigit() or len(compact) < _MIN_UNQUOTED_CHARS


class CardNameIndex:
    """Exact, longest-first matching of card titles and their nicknames against question text."""

    def __init__(
        self,
        titles: Iterable[str],
        aliases: Mapping[str, str] | None = None,
        common_words: Iterable[str] = (),
    ) -> None:
        titles = list(titles)
        self._names = {name for name in map(normalize_name, titles) if name}
        # One-word titles that are also everyday words ("NEXT") match only in their own case or
        # in quotes: normalized name -> title spellings with punctuation removed, case kept.
        common = set(common_words)
        self._exact: dict[str, set[str]] = {}
        for title in titles:
            name = normalize_name(title)
            if name in common and " " not in name:
                spelling = "".join(_CASED_WORD_RE.findall(title.replace("’", "'")))
                self._exact.setdefault(name, set()).add(spelling)
        # Nickname -> card name; a real title always wins, and unindexed cards are skipped.
        self._aliases: dict[str, str] = {}
        for alias, title in (aliases or {}).items():
            key, target = normalize_name(alias), normalize_name(title)
            if key and key not in self._names and target in self._names:
                self._aliases[key] = target
        self._max_words = max(
            (len(name.split()) for name in self._names | self._aliases.keys()), default=0
        )

    def match(self, question: str) -> list[str]:
        """Normalized card names in `question` (nicknames resolved), in order, without
        overlaps or duplicates."""
        cased = question.replace("’", "'")
        text = cased.lower()
        same_length = len(text) == len(cased)  # else case can't be checked: no ambiguous names
        words = list(_WORD_RE.finditer(text))
        found: list[str] = []
        i = 0
        while i < len(words):
            for length in range(min(self._max_words, len(words) - i), 0, -1):
                span = words[i : i + length]
                written = " ".join(w.group() for w in span)
                name = written if written in self._names else self._aliases.get(written)
                if name is None:
                    continue
                start, end = span[0].start(), span[-1].end()
                quoted = _quoted(text, start, end)
                if _needs_quotes(written) and not quoted:
                    continue
                spellings = self._exact.get(written)
                if spellings is not None and not quoted:
                    if not same_length or cased[start:end] not in spellings:
                        continue
                if name not in found:
                    found.append(name)
                i += length
                break
            else:
                i += 1
        return found


def _quoted(text: str, start: int, end: int) -> bool:
    return start > 0 and end < len(text) and text[start - 1] in _QUOTES and text[end] in _QUOTES
