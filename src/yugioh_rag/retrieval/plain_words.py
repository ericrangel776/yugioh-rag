"""Everyday phrases -> game terms, appended to the rulebook query (`docs/specs/plain-words.md`).

Beginners ask in words the rulebook doesn't use ("removed from the game" for banished; the
Glossary itself lists "Banished Cards (Previously Remove from Play)"). Rules for adding an entry:
a common everyday or outdated phrase for one game term; not a card name; matched as whole words,
case-insensitive. Only the rulebook search sees the terms; card text and rulings already use them.
"""

import re

PLAIN_WORDS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), term)
    for pattern, term in (
        (r"\bremov(?:e|ed|es|ing) from (?:the game|play)\b", "banished"),
        (r"\bpick(?:s|ed|ing)? up\b", "draw"),
        (r"\b(?:discard|used|trash|dead) pile\b", "Graveyard"),
        (r"\bturn(?:s|ed|ing)? (?:\w+ )?sideways\b", "change battle position Defense Position"),
        (r"\bsacrific(?:e|ed|es|ing)\b", "Tribute"),
        (r"\b(?:health|hp|hit points)\b", "Life Points"),
        (r"\bput(?:s|ting)? (?:a |my |the |that )?(?:monster|card) down\b", "Normal Summon Set"),
        (r"\bflip(?:s|ped|ping)? (?:it )?over\b", "flip face-up"),
    )
)


def expand_plain_words(query: str) -> str:
    """The query plus the game term of each plain phrase in it, in list order; else unchanged."""
    terms = [term for pattern, term in PLAIN_WORDS if pattern.search(query)]
    return f"{query} {' '.join(terms)}" if terms else query
