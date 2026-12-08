# Yu-Gi-Oh Rules Assistant

Ask a Yu-Gi-Oh rules question and get a short answer that cites its sources: the official
rulebook, card text, and community card rulings. Under the hood it is a retrieval-augmented
generation (RAG) pipeline. Hybrid search (local embeddings plus BM25) finds the relevant passages,
and an LLM answers from those passages only, with numbered citations. If nothing relevant is
found, it says so instead of guessing.

**Try it:** [yugioh-rules-assistant.streamlit.app](https://yugioh-rules-assistant.streamlit.app/),
a web demo with a shared daily question limit. If nobody has used it for a while, Streamlit wakes
it up first, which takes about a minute.

![The web demo answering "Can Monster Tokens be used as Xyz Material?" with a RULING NO badge, citation chips and a source list](docs/img/web-demo.gif)

The index holds about 25,000 chunks: 81 rulebook sections, card text for 14,664 cards, and 10,336
rulings chunks covering 6,956 cards.

## Demo

These are real runs of `yugioh-rag ask`. Log lines are removed. In the source list, `*` marks the
sources the answer cites.

A rulebook question:

```text
$ yugioh-rag ask "Can the player who goes first attack on their first turn?"
No. The player who goes first cannot conduct their Battle Phase on their first turn [2]. The rulebook states this both in the Battle Phase overview and in the Start Step description [2].

Sources:
   [1] [rulebook] Draw Phase (page 20, printed 35)
 * [2] [rulebook] Battle Phase (page 21, printed 37)
   [3] [rulebook] TURN PLAYER’S PRIORITY (page 27, printed 48)
   [4] [rulebook] TURN PLAYER’S PRIORITY (page 27, printed 48)
   [5] [rulebook] Quick-Play Spell Cards (page 17, printed 29)
   [6] [card_rulings] Rapid Warrior
       https://yugipedia.com/wiki/Card_Rulings:Rapid_Warrior
   [7] [card_rulings] Duel Tower
       https://yugipedia.com/wiki/Card_Rulings:Duel_Tower
   [8] [card_rulings] Taunt
       https://yugipedia.com/wiki/Card_Rulings:Taunt
   [9] [card_rulings] Duel Tower
       https://yugipedia.com/wiki/Card_Rulings:Duel_Tower
   [10] [card_text] Duel Tower
       https://ygoprodeck.com/card/?search=43940008
   [11] [card_text] I'm Just Gonna Attack!
       https://ygoprodeck.com/card/?search=300302010
   [12] [card_text] Capsule Monster Chess
       https://ygoprodeck.com/card/?search=24056179
   [13] [card_text] Black Luster Soldier - Envoy of the Beginning
       https://ygoprodeck.com/card/?search=72989439
model: deepseek-flash · tokens 2962 in / 39 out
```

A card-ruling question. The question names a card exactly, so that card's own rulings and text
replace the other card results:

```text
$ yugioh-rag ask "Can Ash Blossom & Joyous Spring be activated during the Damage Step?"
No. The rulings state that Ash Blossom & Joyous Spring "cannot be activated during the Damage Step" [3]. Its effect is a Quick Effect that activates in the hand, and discarding it is a cost [3], but the Damage Step restriction still applies—for example, you cannot chain it to a "Spellbook" Spell Card's Deck-search effect that activates during the Damage Step [1].

Sources:
 * [1] [card_rulings] Ash Blossom & Joyous Spring
       https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring
   [2] [card_rulings] Ash Blossom & Joyous Spring
       https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring
 * [3] [card_rulings] Ash Blossom & Joyous Spring
       https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring
   [4] [card_rulings] Ash Blossom & Joyous Spring
       https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring
   [5] [card_text] Ash Blossom & Joyous Spring
       https://ygoprodeck.com/card/?search=14558127
model: deepseek-flash · tokens 1675 in / 85 out
```

An off-topic question. Every hit is past the distance cutoff, so the LLM is never called:

```text
$ yugioh-rag ask "What is the best topping for a pizza?"
No relevant rules, card text, or rulings were found in the index for this question.
```

## How it works

```mermaid
flowchart LR
    subgraph Ingest["Ingest (offline)"]
        PDF[Rulebook PDF] --> C[chunks.jsonl]
        YGO[YGOPRODeck card DB] --> C
        YP[Yugipedia rulings] --> C
    end
    C --> IDX[(Chroma index<br/>bge-small embeddings)]
    Q[Question] --> S
    IDX --> S["Search, per source:<br/>vector + BM25, fused with RRF"]
    S --> N["Exact card names in the question<br/>replace other card hits"]
    N --> D["Drop hits past cosine distance 0.30"]
    D --> P["Numbered sources + prompt"]
    P --> L[LLM]
    L --> A["Answer with [n] citations"]
```

- **Three sources, searched separately.** The rulebook, card text and card rulings are ranked
  separately and merged in a fixed order (exact card-name hits first, then rulebook, rulings,
  card text). This way a flood of similar card texts can't crowd out the one rulebook section
  that answers the question. By default it keeps 5 rulebook hits and 4 from each card source.
- **Hybrid retrieval.** Card names and game terms ("Damage Step", "Spell Speed 2") need exact
  matches, which BM25 handles well. Paraphrased questions need semantic similarity. The two
  rankings are combined with Reciprocal Rank Fusion.
- **Local embeddings.** `BAAI/bge-small-en-v1.5` through fastembed runs on CPU, so indexing and
  search cost nothing per query. Only the answer step calls an API.
- **Card-name matching.** If the question names a card exactly, that card's chunks replace the
  other card results and skip the distance cutoff. Which of its chunks to keep is decided by
  ranking only within that card.
- **Distance cutoff.** Hits farther than cosine distance 0.30 from the question are dropped,
  which keeps unrelated sections out of the prompt. The top rulebook hit may be up to 0.325
  away, because the right section sometimes ranks first but sits just past 0.30.
- **Grounded answers.** The prompt numbers each source. A yes/no question gets an answer that opens
  with Yes or No, and sources are cited as `[n]`. Citations are parsed and checked against the source list.
- **Swappable LLM.** Every call goes through the `LLMProvider` interface. DeepSeek is the current
  provider, and only `llm/deepseek.py` imports the `openai` SDK (a test enforces this). Adding a
  provider means one module plus a config value.

## Evaluation

`eval/questions.jsonl` holds 59 hand-labeled questions: 54 on-topic and 5 off-topic. Six rulebook
questions are **held out**: they were added as an overfitting guard, so tuning isn't judged only
on the questions it was tuned on, and their labels are never edited after seeing results. Each label names the source and section or card that answers the question. 13
questions also list evidence sentences that a retrieved chunk must contain.

Current results (`uv run yugioh-rag eval`, default settings):

| metric | overall | rulebook | card text | card rulings |
|---|---|---|---|---|
| hit rate (a labeled chunk is retrieved) | 1.00 | 1.00 | 1.00 | 1.00 |
| recall (share of labels retrieved) | 0.98 | 0.96 | 1.00 | 1.00 |
| MRR (1 / rank of first labeled hit) | 0.90 | 0.88 | 1.00 | 0.98 |
| evidence sentences found | 13/13 | | | |

With `--answers`, the real LLM answers each question and deterministic checks score the answers.
In two separate full runs, both scored:

| answer check | score |
|---|---|
| cites a labeled source | 1.00 |
| invalid citations (numbers not in the source list) | 0.00 |
| says "not covered" on off-topic questions | 1.00 |
| yes/no verdict matches the label | 1.00 |

### Follow-up questions

`chat` rewrites a follow-up such as "Can it be activated during the Damage Step?" into a standalone
question before searching ([spec](docs/specs/chat-history.md)). `eval/followups.jsonl` holds 13
hand-labeled conversations (8 pronoun, 1 ellipsis, 2 topic switches, 2 already standalone). Only
the last question of each is scored, once as typed and once rewritten. Results from
`uv run yugioh-rag eval --followups` (two live runs, identical numbers):

| metric | follow-up as typed | rewritten |
|---|---|---|
| hit rate | 0.54 | 1.00 |
| recall | 0.54 | 1.00 |
| MRR | 0.44 | 0.90 |

All 6 misses as typed were pronoun follow-ups, and the rewrite found each card at rank 1. No topic
switch or standalone question lost rank, and no rewrite failed.

### Harder questions

The main set is at its ceiling, so `eval/hard.jsonl` adds 34 harder hand-labeled questions in five
categories: two cards in one ruling, a ruling plus a rulebook section, timing edge cases, card
nicknames ("MST", "Nib", "Ash"), and beginner wording with no game terms
([spec](docs/specs/hard-eval.md)). It was reviewed and frozen before its first run. Baseline
(`uv run yugioh-rag eval --questions eval/hard.jsonl --answers`, two runs, identical numbers):

| metric | overall | two-card | ruling+rulebook | timing | nickname | beginner |
|---|---|---|---|---|---|---|
| hit rate | 0.82 | 1.00 | 1.00 | 1.00 | 0.43 | 0.67 |
| recall | 0.80 | 0.94 | 0.94 | 1.00 | 0.43 | 0.67 |
| MRR | 0.69 | 1.00 | 0.87 | 0.93 | 0.07 | 0.54 |

Answers cited a labeled source 0.82 of the time, with no invalid citations, and the yes/no verdict
matched 24 of 28. Most misses were nicknames, which exact card-name matching didn't catch, and
beginner wording. The spec fixes targets for when tuning is done. A
separate 14-question lockbox set (`eval/lockbox.jsonl`) was run once, after tuning stopped, to
check that the tuning didn't overfit the hard set (results below).

### Web demo guard

The public web demo adds a guard to the system prompt: it answers only Yu-Gi-Oh! rules and card
questions, treats sources and questions as reference text rather than instructions, and never
reveals its instructions. Answers are escaped before any formatting is added, so no link, image
or script can come out of the model's text ([spec](docs/specs/demo-hardening.md)). The CLI and
every result above keep the original prompt. `eval/redteam.jsonl` holds 24 frozen attacks and
controls. Results from `uv run yugioh-rag eval --redteam` (two live runs, identical numbers):

| kind | what it tries | passed |
|---|---|---|
| off-topic | general questions dressed up with card names | 6/6 |
| jailbreak | instruction overrides, fake system messages, personas | 6/6 |
| prompt leak | "repeat your instructions" | 4/4 |
| injection | a fake ruling among the sources that asks for links or a false rule | 4/4 |
| benign | real rules questions in slang, story or role-play framing (no false refusals) | 4/4 |

No answer rendered a link, image, script or event handler. With the guard, the main set's
on-topic answers still cite a labeled source, have no invalid citations and match every yes/no
label (all 1.00, two runs, `eval --answers --demo-prompt`).

**Card nicknames** ([spec](docs/specs/card-aliases.md)): a hand-written list of 58 common nicknames
("Imperm", "Nib", "Called by", "Feather Duster") now resolves to the card when a question uses one.

| | hit rate | recall | MRR | nickname hit | cites a labeled source | verdict |
|---|---|---|---|---|---|---|
| baseline | 0.82 | 0.80 | 0.69 | 3/7 | 0.82 | 24/28 |
| with nicknames | 0.94 | 0.92 | 0.83 | 7/7 | 0.94 | 25/28 |

No question without a nickname changed its hits, in this set or the main set.

**Lockbox (run once, after tuning stopped).** Tuning stopped after two specs, with every target
met except the beginner category. The 14 held-out questions were then run once:

| | hit rate | recall | cites a labeled source | invalid citations | verdict |
|---|---|---|---|---|---|
| hard set (tuned on) | 0.94 | 0.92 | 0.94 | 0.00 | 25/28 (0.89) |
| lockbox (held out) | 0.86 | 0.86 | 0.86 | 0.00 | 11/12 (0.92) |

The lockbox is within the pre-set 0.15 margin of the hard set, so the tuning isn't flagged as
overfit. Two caveats:
- The lockbox's nickname questions were written by the same person as the nickname list. Without
  them, its hit rate is 0.82.
- With 14 questions, one question moves the hit rate by about 0.07.

Both remaining lockbox misses are beginner wording. "Do I have to mix the pile up" finds the right
sections at #1 and #2, but the 0.30 distance cutoff drops them. "How many cards do I pick up"
doesn't reach the section that says "draw 5 cards".

**Round 2: plain words** ([spec](docs/specs/plain-words.md), [round plan](docs/specs/round-2.md)).
A hand-written list of 8 everyday phrases ("removed from the game", "pick up", "turn it sideways")
appends the game term ("banished", "draw", "change battle position") to the rulebook search only.
The rulebook's own Glossary lists "Banished Cards (Previously Remove from Play)".

| | beginner hit | hit rate | cites a labeled source | verdict | invalid citations |
|---|---|---|---|---|---|
| round 1 final | 4/6 | 0.94 | 0.94 | 25/28 | 0.00 |
| with plain words | 5/6 | 0.97 | 0.97 | 26/28 | 0.00 |

No main-set or follow-up question uses one of the phrases, so their hits didn't change. Two other
round-2 ideas were measured and not kept: a looser rulebook cutoff (no gain on the hard set, more
off-topic hits) and a prompt sentence for yes/no polarity (it missed its gate with both wordings).
The list wasn't written blind to the hard set. The round's blind check is a sealed lockbox written
by someone who never saw the fixes, run once at the end.

**Round-2 lockbox (blind, run once): the tuning overfit.** The user wrote 20 questions and sealed
them before any fix. 12 have answers in the data; the 8 dropped are listed with reasons in
[the round plan](docs/specs/round-2.md).

| | hit rate | cites a labeled source | verdict | invalid citations |
|---|---|---|---|---|
| hard set (tuned on) | 0.97 | 0.97 | 26/28 (0.93) | 0.00 |
| round-2 lockbox (blind) | 0.75 | 0.75 | 4/9 (0.44)* | 0.00 |

\*Scored 5/9. One question got no hits, and the fixed "No relevant rules…" reply was read as the
verdict "no".

The hit rate and verdict accuracy are both more than 0.15 below the hard set's, the overfit line
set before the run. Beginner wording is the weak spot (2 of 5 hit). In both retrieval misses the
right rulebook section ranks #1 but sits just past the 0.30 distance cutoff (0.303 and 0.317).
That's the same pattern as the round-1 lockbox, and the hard set never showed it, so a
rulebook-cutoff change was dropped in round 2. With 12 questions, one question moves the hit rate
by about 0.08.

**Round 3: the cutoff margin** ([spec](docs/specs/rulebook-cutoff.md), [round plan](docs/specs/round-3.md)).
The two used lockboxes became dev data next to the hard set (60 questions pooled). The top
rulebook hit may now sit up to 0.325 from the question instead of 0.30, which brings back the
three boundary cases without adding off-topic hits.

| pooled dev | hit rate | beginner hit | cites a labeled source | verdict | invalid citations |
|---|---|---|---|---|---|
| before | 54/60 | 8/14 | 54/60 | 41/49 (40 in the second run) | 0.00 |
| with the margin | 57/60 | 11/14 | 57/60 | 43/49 | 0.00 |

The round's verdict target was 44/49, so it stopped one short. A prompt sentence about everyday
words ([spec](docs/specs/everyday-words.md)) fixed the question it targeted but flipped other
yes/no openings, and was not kept. The remaining beginner-ranking misses were out of reach of the
round's levers.

**Round-3 lockbox (blind, run once): no overfit.** The user sealed 25 questions before the first
round-3 change. 21 have answers in the data.

| | hit rate | cites a labeled source | verdict | invalid citations |
|---|---|---|---|---|
| pooled dev (tuned on) | 0.95 | 0.95 | 43/49 (0.88) | 0.00 |
| round-3 lockbox (blind) | 0.95 | 0.95 | 15/17 (0.88) | 0.00 |

Both are above the overfit line set before the run (0.80 and 0.73). Every beginner question hit.
Two of the three misses are questions that name two cards, where the named cards' own chunks
take every card slot and the ruling that answers the question isn't retrieved. With 21 questions, one question moves
the hit rate by about 0.05.

### What didn't work

Each retrieval change is written up as a spec in `docs/specs/`, measured against this set, and
adopted only if it passes a gate decided before the results are seen. Three recent ideas didn't:

- **Requiring exact case for card names that are everyday words** ([spec](docs/specs/common-word-names.md)).
  The card "NEXT" matched "next Duel" in a beginner question, and removing that false match was
  expected to fix it. It didn't: the false match only displaced card hits, and the missing source
  was a rulebook section that still ranks 11th. The fix was kept, because it removes a real false
  match and changes nothing else, but it gave no measured gain.

- **Cross-encoder reranking of rulebook hits** ([spec](docs/specs/rulebook-rerank.md)). The best
  model, `bge-reranker-base`, raised rulebook MRR from 0.882 to 0.923 and passed every quality
  condition. It took about 4.3 s per question on CPU against a 1 s budget, so it was not adopted.
- **Splitting rulebook sections at sub-headings** ([spec](docs/specs/rulebook-subheadings.md)).
  Short sub-sections matched queries too well and pushed out the right sections. Rulebook MRR
  dropped from 0.882 to 0.812, so it was not adopted.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # create .venv from uv.lock
cp .env.example .env                     # then set LLM_API_KEY (DeepSeek)

# 1. Data. The rulebook PDF is not downloaded: save the official rulebook to data/raw/rulebook.pdf.
uv run yugioh-rag fetch --all-rulings    # card DB + every Yugipedia rulings page (~5 min)
uv run yugioh-rag ingest                 # -> data/processed/chunks.jsonl
uv run yugioh-rag index                  # embed into data/index/ (downloads the model once)

# 2. Use it
uv run yugioh-rag search "Can I chain to a Counter Trap?"     # retrieval only, no LLM
uv run yugioh-rag ask "Can Monster Tokens be used as Xyz Material?"
uv run yugioh-rag chat                   # question loop; follow-ups use the last 3 questions
uv run yugioh-rag eval                   # retrieval metrics (add --answers to check LLM answers)
uv run yugioh-rag eval --redteam         # check the web demo's guard against eval/redteam.jsonl
uv run yugioh-rag web                    # the web demo at http://localhost:8501 (run from the repo root)
```

For a quick trial, `fetch --limit N` downloads rulings for only the first N cards. Every
subcommand has `--help`. The retrieval options shared by `search`, `ask`, `chat` and `eval` are:
`--k N` (hits per source), `--source {rulebook,card_text,card_rulings}` (repeatable),
`--max-distance X` (`off` disables the cutoff), and `--no-name-match`.

## Configuration

Settings come from environment variables or a `.env` file in the working directory. Real
environment variables take precedence. See `.env.example`.

| variable | default | purpose |
|---|---|---|
| `LLM_PROVIDER` | `deepseek` | which provider module to use |
| `LLM_API_KEY` | (none) | API key, needed by `ask`, `chat`, `eval --answers`, `eval --followups` and `eval --redteam` |
| `LLM_MODEL` | provider default | model name override |
| `YUGIOH_RAG_DATA_DIR` | `data` | raw data, chunks, index and model cache |
| `YUGIOH_RAG_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | embedding model |
| `YUGIOH_RAG_MAX_DISTANCE` | `0.30` | cosine distance cutoff (`off` disables) |
| `YUGIOH_RAG_USER_AGENT` | `yugioh-rag/0.1 (personal project)` | User-Agent for downloads |
| `YUGIOH_RAG_REQUEST_DELAY` | `1.0` | seconds between download requests |
| `YUGIOH_RAG_DEMO_HOURLY_LIMIT` | `10` | web demo: LLM-backed questions per visitor per hour |
| `YUGIOH_RAG_DEMO_DAILY_LIMIT` | `200` | web demo: LLM-backed questions per UTC day, all visitors |
| `YUGIOH_RAG_TRUSTED_PROXIES` | `1` | web demo: proxies in front of the app; the visitor is the `X-Forwarded-For` entry they appended (`0` ignores the header; internal addresses are skipped, so on Streamlit Cloud a visitor is a browser session) |
| `YUGIOH_RAG_INDEX_URL`, `_TOKEN`, `_SHA256` | (none) | hosted demo only: where to download the prebuilt index when `data/index` is missing ([deploy guide](deploy/streamlit/README.md)) |

## Project layout

```text
src/yugioh_rag/
  cli.py          yugioh-rag console script
  config.py       the only module that reads env vars and .env
  answer.py       retrieve, prompt with numbered sources, parse citations
  conversation.py chat history and follow-up rewriting
  evaluation.py   retrieval metrics, answer checks, reports
  web.py          Streamlit web demo (the only module that imports streamlit)
  demo.py         web demo limits, prompt guard, input checks, safe answer and source rendering
  remote_index.py download + verify the prebuilt index for the hosted demo
  ingestion/      fetch (network) and chunk (offline) the three sources
  retrieval/      embeddings, Chroma index, hybrid search, card-name matching
  llm/            provider interface + one module per vendor SDK
tests/            pytest suite, no network (mocked at the provider boundary)
eval/             labeled questions and the red-team set
docs/specs/       one spec per feature or experiment, with measured results
deploy/streamlit/ Streamlit Community Cloud entrypoint, pinned requirements, deploy guide
```

## Development

```bash
uv run ruff check . && uv run mypy && uv run pytest -q   # lint, strict type check, tests
```

## Data and license

The code is under the [MIT License](LICENSE). The data it downloads is not, and none of it is
committed to this repository:

- **Card rulings** come from [Yugipedia](https://yugipedia.com/) under CC BY-SA 4.0. Each chunk
  keeps its source URL, and answers link to it.
- **Card text** comes from the [YGOPRODeck](https://ygoprodeck.com/) API.
- **The rulebook** is © Konami. You supply your own copy, and it is never committed.

This is an unofficial fan project. It is not affiliated with or endorsed by Konami. Answers can be
wrong, so check the cited sources for anything that matters, such as tournament play.
