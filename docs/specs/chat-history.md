# Spec: Follow-up questions in `chat` (history + query rewriting, gated on measurement)

## Goal
`chat` treats every line as standalone (`docs/specs/ask.md`, out of scope there), so a follow-up
like "Can it be activated during the Damage Step?" searches for "it" and misses the card.
Keep the last 3 turns and, before searching, have the LLM **rewrite the follow-up into one
standalone question**. Search, card-name matching and the answer prompt then run on that
question, unchanged. The change is adopted (on by default in `chat`) only if it clears the gate on a
new hand-labeled follow-up set.

## Out of scope
- History in `ask` (one question, nothing to follow up) or in the regular `eval`.
- Sending previous answers to the answering call. That prompt stays "standalone question + fresh
  numbered sources", so `[n]` always refers to the current source list.
- Saving sessions to disk, or history across `chat` runs.
- A separate (cheaper) model or provider for the rewrite. It uses the configured provider and model.
- Heuristics that skip the rewrite (e.g. "the question names a card"). With history, every turn is
  rewritten. The prompt returns standalone questions unchanged.
- Streaming, colors or other terminal UI changes beyond the lines below.

## Decisions
From the interview (2026-12-03):
- **LLM rewrite** of the follow-up (not concatenating questions for search, not both).
- The answering call sees **the standalone question only**, plus fresh sources, as today.
- History: the **last 3 turns**. `/new` clears it.
- Measured on a **hand-labeled follow-up set** (`eval --followups`). I draft the set below; you
  review the labels before the rewrite is ever run.
- Chat shows the rewritten question **only when it differs** from what was typed.
- Gate: rewritten follow-ups reach hit rate ≥ 0.90 and MRR ≥ raw + 0.25, and standalone follow-ups
  lose no rank (details under Gate).

Not asked; stated as assumptions:
- History stores the **standalone** (rewritten) question and the answer text with `[n]` markers
  removed and cut to 400 characters. Old citation numbers mean nothing in the next turn.
- A turn with no hits (`NO_CONTEXT_ANSWER`) is still stored. It's short, and it keeps the topic
  visible to the next rewrite.
- `/reset` is an alias of `/new`. `chat --no-history` restores today's behavior exactly (an off switch
  and a baseline).
- In the follow-up eval, history turns are **answered live** by the real `Answerer`, as in chat, so
  the rewrite sees realistic answers. Only the last question of each conversation is scored. Two
  runs, like the answer evals, because the rewrite isn't deterministic.

## Design

### `src/yugioh_rag/conversation.py` (new)
Imports only `yugioh_rag.answer` and `yugioh_rag.llm` (no vendor SDK).
```python
HISTORY_TURNS = 3
HISTORY_ANSWER_CHARS = 400
MAX_REWRITE_CHARS = 400        # longer replies are treated as a failed rewrite
REWRITE_MAX_TOKENS = 128

REWRITE_PROMPT = (
    "You rewrite the last question of a Yu-Gi-Oh! rules conversation so it can be understood "
    "on its own. Replace references such as 'it', 'that card', 'the monster' or 'and X?' with "
    "the exact card names and game terms from the conversation, keeping card names exactly as "
    "written, including quotes. If the question is already standalone or changes topic, return "
    "it unchanged. Do not answer it. Reply with the question only."
)

@dataclass(frozen=True)
class Turn:
    question: str              # the standalone question that was searched
    answer: str                # citations stripped, whitespace collapsed, cut to 400 chars + "…"

@dataclass(frozen=True)
class Rewrite:
    question: str              # what to search with
    changed: bool              # differs from the input (case/whitespace-insensitive)
    completion: Completion | None   # None: no history (no call) or fallback after a bad reply
    fallback: bool = False     # the reply was empty/too long, so the input is used as typed

@dataclass(frozen=True)
class ChatTurn:
    answer: Answer
    rewrite: Rewrite

def history_answer(text: str) -> str: ...
def build_rewrite_messages(history: Sequence[Turn], question: str) -> list[Message]: ...
def parse_rewrite(text: str, fallback: str) -> tuple[str, bool]:
    """First non-empty line; strip a leading 'Standalone question:' / 'Question:' label and
    wrapping quotes only when the whole line is wrapped in one pair and holds no other quote of that kind
    (so '"A Case for K9" ...' survives); empty or > MAX_REWRITE_CHARS -> (fallback, True)."""

class Conversation:
    def __init__(self, answerer: Answerer, provider: LLMProvider, *,
                 max_turns: int = HISTORY_TURNS) -> None: ...   # max_turns < 1 -> ValueError
    @property
    def history(self) -> tuple[Turn, ...]: ...
    def rewrite(self, question: str) -> Rewrite:
        """No history -> Rewrite(question, False, None), no LLM call. LLMError propagates."""
    def ask(self, question: str) -> ChatTurn:
        """rewrite -> answerer.answer(rewrite.question) -> append Turn, keep last max_turns."""
    def reset(self) -> None: ...
```
`build_rewrite_messages` gives a system message (`REWRITE_PROMPT`) and one user message:
```
Conversation:
Q: <turn.question>
A: <turn.answer>
...

Last question: <question>
```
`answer.py` is unchanged. `Answer.question` is the standalone question.

### `src/yugioh_rag/cli.py`
- Split `_make_answerer` into a helper returning `(provider, Answerer)`. `ask` behavior is unchanged.
- `chat`: build a `Conversation` unless `--no-history`. The intro line becomes
  `Ask a rules question. Follow-ups use the last 3 questions; "/new" starts over. Blank line to skip, "exit" or Ctrl-D/Ctrl-Z to quit.`
  (`--no-history` keeps today's line.)
- Each turn: if `rewrite.changed`, print `(searching: <question>)` before the answer. On
  `rewrite.fallback`, print to stderr: `Could not rewrite the follow-up; searching with it as typed.`
- `/new` and `/reset` (case-insensitive) clear the history and print `(new conversation)`.
- Errors as today: `LLMAuthError` → exit 1. Any other `LLMError` during the rewrite → stderr
  `LLM request failed: ...`, the turn is skipped, nothing is stored and the session continues (same
  as an answer failure).
- The footer still reports the answering call's tokens only.

### `src/yugioh_rag/evaluation.py` (follow-up section) and `eval/followups.jsonl` (new)
One JSON object per line:
```json
{"id": "fu-ash-damage-step", "kind": "pronoun", "history": ["What does Ash Blossom & Joyous Spring do?"], "question": "Can it be activated during the Damage Step?", "expected": [{"source": "card_rulings", "title": "Ash Blossom & Joyous Spring"}], "notes": ""}
```
- `kind` ∈ `pronoun`, `ellipsis`, `switch`, `standalone`. `history` holds 1–3 questions, and
  `expected` is non-empty (no off-topic cases). Unknown keys, duplicate ids and an empty `history`
  are `ValueError`, as `load_questions` does.
```python
@dataclass(frozen=True)
class FollowupCase:
    id: str
    kind: Literal["pronoun", "ellipsis", "switch", "standalone"]
    history: tuple[str, ...]
    target: EvalQuestion          # id, the follow-up text, expected labels

def load_followups(path: Path) -> list[FollowupCase]: ...

@dataclass(frozen=True)
class FollowupResult:
    case_id: str
    kind: str
    rewritten: str
    fallback: bool
    raw: RetrievalResult          # search with the follow-up as typed
    rewrite: RetrievalResult      # search with the rewritten question

def run_followup_eval(cases, searcher, make_conversation: Callable[[], Conversation], *,
                      per_source=None, sources=None) -> list[FollowupResult]:
    """Fresh Conversation per case; ask() each history question (live answers), then
    rewrite() the follow-up and search both texts. LLMAuthError propagates; another LLMError
    marks that case failed and the run goes on."""
def followup_metrics(results) -> dict[str, Metrics]   # "raw", "rewrite" via _ranking_metrics
def format_followup_report(results, ...) -> str
def followup_report_to_json(results, meta) -> dict[str, object]
```
Labels are checked with the existing `validate_labels([c.target for c in cases], chunks)` before
any LLM call.

`eval --followups [PATH]` (default `eval/followups.jsonl`) needs `LLM_API_KEY`. It can't be combined
with `--questions` or `--answers` (argparse error, exit 2). `--k`, `--source`, `--max-distance`,
`--no-name-match`, `--out` and `--verbose` work as usual. Report:
```
Follow-ups: 13 conversations (pronoun 8, ellipsis 1, switch 2, standalone 2), k=...
            hit_rate 0.xx  recall 0.xx  mrr 0.xx      (raw follow-up)
            hit_rate 0.xx  recall 0.xx  mrr 0.xx      (rewritten)
standalone/switch rank losses: 0    rewrite fallbacks: 0    failed: 0
```
`--verbose` lists each case with the raw and rewritten question and the first relevant rank of each.
`--out` meta matches regular eval (`llm_provider`, model, `git_commit`, ...) and adds `history_turns`.

### Docs
`CLAUDE.md` Commands (`chat [--no-history]`, `eval --followups`) and Architecture
(`conversation.py`, `eval/followups.jsonl`). `README.md` chat line ("follow-ups use the last 3
questions"). That happens after PR #14 merges.

## Draft follow-up set (review before implementation)
Labels reuse sources and titles already in `eval/questions.jsonl`. Every title was checked against
`data/processed/chunks.jsonl`. Only the last question is scored.

| id | kind | history | follow-up (scored) | expected |
|---|---|---|---|---|
| fu-ash-damage-step | pronoun | What does Ash Blossom & Joyous Spring do? | Can it be activated during the Damage Step? | card_rulings: Ash Blossom & Joyous Spring |
| fu-veiler-flip | pronoun | What does Effect Veiler do? | If the monster it negated is flipped face-down and then face-up again that turn, is it still negated? | card_rulings: Effect Veiler |
| fu-lacooda-face-up | pronoun | What does 3-Hump Lacooda do? | Do I still draw 3 if it's no longer face-up when the effect resolves? | card_rulings: 3-Hump Lacooda |
| fu-nibiru-monk | pronoun | When can I activate Nibiru, the Primal Being? | What happens if Summoner Monk is the only face-up monster when it resolves? | card_rulings: Nibiru, the Primal Being |
| fu-maxx-c-banished | pronoun | What does Maxx "C" do? | If it gets banished from the GY after resolving, do I still draw that turn? | card_rulings: Maxx "C" |
| fu-torrential-set | pronoun | When can Torrential Tribute be activated? | Does it work when my opponent Normal Sets a monster? | card_rulings: Torrential Tribute |
| fu-equip-leaves | pronoun | How do Equip Spell Cards work? | What happens to it when the equipped monster leaves the field? | rulebook: Equip Spell Cards |
| fu-xyz-token | pronoun | How do I Xyz Summon? · Do the materials have to be face-up? | Can a Monster Token be one of them? | rulebook: TURN PLAYER'S PRIORITY; card_rulings: Monster Token |
| fu-raigeki-mirror | ellipsis | Which monsters does Raigeki destroy? | And Mirror Force? | card_text: Mirror Force; card_rulings: Mirror Force |
| fu-ash-to-solemn | switch | Can Ash Blossom & Joyous Spring be activated during the Damage Step? | What do I have to pay to activate Solemn Judgment? | card_text: Solemn Judgment; card_rulings: Solemn Judgment |
| fu-battle-to-reborn | switch | Can the player who goes first attack on their first turn? | Which Graveyard can Monster Reborn Special Summon from? | card_text: Monster Reborn |
| fu-pot-standalone | standalone | What does Pot of Greed do? · Which monsters does Raigeki destroy? | How long does Swords of Revealing Light stay on the field? | card_text: Swords of Revealing Light; card_rulings: Swords of Revealing Light |
| fu-first-turn-standalone | standalone | How do Equip Spell Cards work? | Can the player who goes first attack on their first turn? | rulebook: Battle Phase |

So the counts are pronoun 8 (one has 2-turn history), ellipsis 1, switch 2, standalone 2. "Standalone
rank losses" covers the 4 switch and standalone cases. Their raw follow-ups already work in the
regular eval, so the rewrite must not hurt them. After your review, the set is frozen: labels are
not edited after seeing results, as with the `holdout-` questions.

## Gate (step 3)
Adopt (history on by default in `chat`) only if **both** live runs show:
1. Rewritten: hit rate ≥ 0.90 over all 13 cases.
2. Rewritten MRR ≥ raw MRR + 0.25.
3. No `switch`/`standalone` case ranks lower rewritten than raw, and none drops out of the hits.
4. Rewrite fallbacks + failed cases ≤ 1.

If it fails: record both runs under "Result", leave `chat` as it is today (no CLI wiring merges),
and stop. The likely next steps would be prompt changes or a different strategy, each in its own spec.

## Result (step 3, 2026-12-03)
Two live runs at commit `55a2fd0` (`deepseek-flash`, default k, all sources;
`eval/runs/followups-{1,2}.json`, not committed):

| run | raw hit / recall / MRR | rewritten hit / recall / MRR | rank losses | fallbacks | failed |
|---|---|---|---|---|---|
| 1 | 0.54 / 0.54 / 0.44 | 1.00 / 1.00 / 0.90 | 0 | 0 | 0 |
| 2 | 0.54 / 0.54 / 0.44 | 1.00 / 1.00 / 0.90 | 0 | 0 | 0 |

**Gate passed in both runs:** 1. hit rate 1.00 ≥ 0.90. 2. MRR 0.90 ≥ 0.44 + 0.25. 3. No switch or
standalone case lost rank. 4. No fallbacks or failures. History goes on by default in `chat` (step 4).

Notes:
- All 6 raw misses were pronoun cases (Ash, Veiler, Lacooda, Nibiru, Maxx "C", Torrential). The
  rewrite named the card in all 6 and got rank 1 every time. The other 7 cases kept the same rank.
- The wording differs between the runs even at temperature 0 (e.g. Veiler, Lacooda, Mirror Force),
  but every rank came out the same.
- The rewrite often puts card names in quotes (`"Torrential Tribute"`), and in run 2 it wrote
  `"Maxx "C""`. Name matching and search still found every card.
- `fu-battle-to-reborn` ranks 5 both raw and rewritten (the rulebook comes before card_text in the
  merged list), so it is no loss.

## Edge cases
| Case | Behavior |
|---|---|
| First turn / right after `/new` | No rewrite call; question used as typed; no `(searching: ...)` line |
| Follow-up already standalone | Rewrite returns it unchanged (case/space-insensitive) → no `(searching: ...)` line |
| Rewrite reply empty, only whitespace, or > 400 chars | Use the question as typed; stderr warning; turn still answered and stored |
| Rewrite reply has several lines / a "Question:" label / wrapping quotes | First non-empty line, label and wrapping quotes stripped |
| Question starts with a quoted card name (`"A Case for K9" ...`) | Quotes kept (not a wrapping pair) |
| Rewrite raises `LLMAuthError` | Exit 1, as today |
| Rewrite raises other `LLMError` | `LLM request failed: ...`; turn skipped, history unchanged, session continues |
| Answer has no hits (`NO_CONTEXT_ANSWER`) | Turn stored with that text |
| More than 3 turns | Oldest dropped; the rewrite sees the last 3 |
| Answer with `[n]` citations | Stored without them; long answers cut to 400 chars + `…` |
| `/new`, `/NEW`, `/reset` | History cleared, `(new conversation)`; not sent to the LLM |
| `chat --no-history` | Byte-for-byte today's behavior (test compares output) |
| `eval --followups` with `--answers` or `--questions` | argparse error, exit 2 |
| `eval --followups` without `LLM_API_KEY` | Config error exit 1 before loading the index (same as `--answers`) |
| Follow-up label not in the index | Error listing it (existing `validate_labels`), exit 1, before any LLM call |
| `followups.jsonl`: empty `history`, unknown `kind`, empty `expected`, duplicate id | `ValueError` with line number, exit 1 |

## Steps
Each step ends with `uv run ruff check . && uv run mypy && uv run pytest -q` passing.
0. **You review** the draft set above (labels and wording). I write it to `eval/followups.jsonl`
   unchanged after that.
1. **`conversation.py`, test first** (`tests/test_conversation.py`, fake provider returning queued
   replies, fake searcher): no call on the first turn; history passed to the rewrite; last-3
   window; `/new` via `reset()`; `history_answer` strips `[n]` and truncates; `parse_rewrite` cases
   from the edge-case table; `changed` is case/space-insensitive; fallback; `LLMError` propagates
   and stores nothing. Commit `feat: rewrite follow-up questions from chat history`.
2. **Follow-up eval, test first** (`tests/test_evaluation.py`, `tests/test_cli_eval.py`): loader
   validation; `run_followup_eval` with fakes (raw vs rewrite searched, history answered first,
   failure recorded); metrics; report; argparse exclusivity; config error before the index.
   Write `eval/followups.jsonl`. Commit `feat: eval --followups`.
3. **Gate.** `uv run yugioh-rag eval --followups --out eval/runs/followups-1.json`, then `-2`.
   Record both in this spec under "Result". **Stop here if it fails.**
4. **Chat wiring, test first** (`tests/test_cli_ask.py`, `input` monkeypatched): `(searching: ...)`
   only when changed; `/new` and `/reset`; fallback warning; rewrite `LLMError` continues; auth
   error exits 1; `--no-history` output equals today's. Commit `feat: follow-up questions in chat`.
5. **Docs** (CLAUDE.md, README once #14 is merged). Commit `docs: note chat history`.

## Verification
- Full check after each step (above). Show the output.
- `uv run yugioh-rag eval` (regular set) gives the same metrics as before (hit 1.00, recall 0.98,
  MRR 0.90, evidence 13/13), because the `Answerer` and search are untouched.
- Gate numbers from step 3, both runs, recorded in this spec.
- A manual `uv run yugioh-rag chat` session, pasted into the PR:
  `What does Ash Blossom & Joyous Spring do?` → `Can it be activated during the Damage Step?` (shows
  `(searching: ...)` and cites Ash rulings) → `/new` → `Can it be activated during the Damage Step?`
  (no rewrite; generic hits). Then `exit`.
- `uv run yugioh-rag chat --no-history` behaves as today.
