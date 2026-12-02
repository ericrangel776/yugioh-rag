# Spec: Evaluation set + `eval` command

## Goal
Give the project a repeatable score, so retrieval and answer changes can be measured instead of
guessed. A hand-labeled question set (`eval/questions.jsonl`) and a `yugioh-rag eval` command
report retrieval metrics offline (recall, hit rate, MRR, noise per source), and with
`--answers` also run cheap, deterministic checks on real LLM answers. The first run is the
baseline for the next specs (filler-hit fix, prompt tuning, card-name boosting).

## What the `ask` PR showed (this spec measures these; it does not fix them)
1. **Filler hits.** The index has only 22 `card_rulings` chunks covering 8 cards, and every search
   returns `per_source` (4) hits from each source. So nearly every answer gets the same unrelated
   rulings (Called by the Grave, Ash Blossom, "A Case for K9"). Off-topic questions still get
   12 sources. Measured by: per-source **noise rate** and **off-topic hits returned**.
2. **Exception before the rule.** "Can I activate a Trap the turn I Set it?" was answered
   "Yes, but only if..." when the rule is "No" (with card-text exceptions). Measured by: the
   **verdict** check under `--answers`.
3. **Model alias.** Requesting `deepseek-chat` came back as `deepseek-flash`. The JSON results
   record both the requested and the reported model.
4. **`·` became `�` when piped.** `eval` output is ASCII-only. The `ask` footer is not changed.

## Out of scope
- Fixing the filler hits (score cutoff, dynamic quotas, fetching more rulings): next spec,
  judged by this eval.
- Changing `SYSTEM_PROMPT` (verdict-first wording): later, judged by `--answers`.
- An LLM-as-judge, answer similarity scoring, or expected-answer text.
- `--compare OLD.json`, pass/fail thresholds, running eval in CI (the index isn't in the repo).
- Exact chunk-id labels (labels are source + title).
- Changing the `ask` footer character.

## Decisions (from the interview)
- Gold labels: **source + title**, matched on a normalized title. Any chunk of that section
  counts. Labels are checked against the index, so typos fail loudly.
- Scope: **retrieval metrics by default** (offline, free), plus **`--answers`** for deterministic
  answer checks (cites an expected source, no invalid citations, "not covered" on off-topic,
  leading yes/no verdict). No LLM judge.
- Filler problem: **measure only**.
- Question set: Claude drafts **~40** questions from the real index; the user reviews them
  (especially the rulings ones) before the baseline is recorded. Committed at `eval/questions.jsonl`.
- Output: **ASCII table + optional `--out FILE` JSON** with per-question results and run metadata.
- Exit code: **report only**. Exit 0 whenever it runs, whatever the scores.

## Design

### Question file: `eval/questions.jsonl` (committed; `eval/runs/` gitignored)
One JSON object per line:
```json
{"id": "trap-set-same-turn",
 "question": "Can I activate a Trap Card the same turn I Set it?",
 "expected": [{"source": "rulebook", "title": "Normal Trap Cards"},
              {"source": "rulebook", "title": "Trap Cards"}],
 "verdict": "no",
 "notes": "General rule is no; cards like Solemn Accusation are exceptions."}
```
- `id`: required, unique, `[a-z0-9-]+`.
- `question`: required, not blank.
- `expected`: list of labels, required key. **Empty list = off-topic question** (the right answer is
  "not covered", and every hit is noise).
- `verdict`: optional, `"yes"` or `"no"`; only for yes/no questions. Not allowed when `expected` is empty.
- `notes`: optional free text (why the labels are what they are, doubts for the reviewer).
- Unknown keys: `ValueError` (catches typos like `"expcted"`).

### `src/yugioh_rag/retrieval/search.py` (small change)
Add a read-only property so eval can validate labels without loading the index twice:
```python
@property
def chunks(self) -> tuple[Chunk, ...]: ...   # every indexed chunk, in load order
```

### `src/yugioh_rag/evaluation.py` (new; named so it doesn't shadow the `eval` builtin)
```python
Verdict = Literal["yes", "no"]

@dataclass(frozen=True)
class GoldLabel:
    source: Source
    title: str

@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected: tuple[GoldLabel, ...]
    verdict: Verdict | None = None
    notes: str = ""
    @property
    def off_topic(self) -> bool: ...          # not self.expected

def load_questions(path: Path) -> list[EvalQuestion]: ...
def normalize_title(title: str) -> str: ...
def validate_labels(questions: Sequence[EvalQuestion], chunks: Sequence[Chunk]) -> list[str]: ...

@dataclass(frozen=True)
class RetrievalResult:
    question_id: str
    hits: list[tuple[Source, str, bool]]      # (source, title, relevant) in returned order
    found: list[GoldLabel]                    # expected labels matched by at least one hit
    missing: list[GoldLabel]
    first_relevant_rank: int | None           # 1-based in the returned list
    @property
    def label_recall(self) -> float | None: ...   # found / expected; None when off-topic

def score_retrieval(question: EvalQuestion, hits: Sequence[Hit]) -> RetrievalResult: ...

@dataclass(frozen=True)
class AnswerCheck:
    question_id: str
    answer_text: str
    cites_expected: bool | None      # a cited source matches a label; None when off-topic
    no_invalid_citations: bool
    says_not_covered: bool | None    # only for off-topic questions
    verdict: Verdict | None          # leading yes/no found in the answer
    verdict_ok: bool | None          # None when the question has no verdict
    error: str | None                # LLMError message; the other fields are then None/False
    model: str | None                # model the API reported

def leading_verdict(text: str) -> Verdict | None: ...
def says_not_covered(text: str) -> bool: ...
def check_answer(question: EvalQuestion, answer: Answer) -> AnswerCheck: ...

@dataclass(frozen=True)
class EvalReport:
    per_source: int
    sources: list[Source]                     # the sources searched
    retrieval: list[RetrievalResult]
    answers: list[AnswerCheck]                # empty unless --answers
    skipped: list[str]                        # question ids with no labels left after --source

    def metrics(self) -> dict[str, float | int | None]: ...         # overall
    def source_metrics(self) -> dict[Source, dict[str, float | int | None]]: ...

def run_eval(questions: Sequence[EvalQuestion], searcher: Searcher, *, per_source: int = 4,
             sources: Sequence[Source] | None = None,
             answerer: Answerer | None = None) -> EvalReport: ...
def report_to_json(report: EvalReport, meta: Mapping[str, object]) -> dict[str, object]: ...
def format_report(report: EvalReport, *, verbose: bool = False) -> str: ...   # ASCII only
```
Reuse `Searcher`, `Answerer`, `Answer`, `NO_CONTEXT_ANSWER` from `answer.py` and `Hit` from
`retrieval/search.py`. No new dependencies (`difflib`, `json`, `re` only).

**Details**
- `load_questions`: missing file -> `FileNotFoundError`. Blank lines skipped. Any bad line ->
  `ValueError(f"{path}:{lineno}: <reason>")`: invalid JSON, missing/blank `id` or `question`,
  bad `id` pattern, duplicate `id`, `expected` not a list, label without `source`/`title`,
  unknown source, `verdict` not yes/no, `verdict` on an off-topic question, unknown key.
  Empty file (no questions) -> `ValueError`. Read with `encoding="utf-8-sig"`.
- `normalize_title`: lowercase, then join the `[a-z0-9]+` runs with single spaces. So
  `TURN PLAYER�S PRIORITY` (a PDF glyph problem in the index) and `Turn Player's Priority`
  both become `turn player s priority`. Matching always compares `(source, normalize_title)`.
- `validate_labels`: for each label not present in the chunks, an error string
  `"<question id>: no <source> chunk titled '<title>' (did you mean: 'A', 'B'?)"` using
  `difflib.get_close_matches` on that source's normalized titles. Returns `[]` when all good.
- `score_retrieval`: a hit is relevant when its `(source, normalized title)` equals any label.
  `first_relevant_rank` is the 1-based position in the returned (score-sorted) list.
- `leading_verdict`: strip leading whitespace, Markdown (`*`, `_`, `#`, `>`), and quotes from the
  answer. Look at the first word: `yes` -> `"yes"`, `no`/`not`/`cannot`/`can't` -> `"no"`,
  anything else -> `None`. "Yes, but only if..." -> `"yes"`, so the Trap case fails.
- `says_not_covered`: case-insensitive regex over the whole text for
  `do(es)? not cover|don't cover|not covered|no relevant|not (found|mentioned) in the (sources|rules)`,
  or the text equals `NO_CONTEXT_ANSWER`.
- `check_answer`: `cites_expected` = any cited source number whose hit is relevant;
  `no_invalid_citations` = `not answer.invalid_citations`; `model` = `answer.completion.model`
  (`None` if the LLM wasn't called).
- `run_eval`:
  - With `sources` given, labels from other sources are dropped. A question left with no labels
    (and not off-topic to begin with) is skipped and listed in `skipped`.
  - Per question: `searcher.search(question, per_source=..., sources=...)`, then `score_retrieval`.
  - With `answerer`: `answerer.answer(question)` per question, then `check_answer`. This searches
    again; that's fine (retrieval is deterministic and cheap compared with the LLM call).
    `LLMAuthError` propagates (every later call would fail too). Any other `LLMError` ->
    `AnswerCheck(error=str(exc), ...)` and the run continues.
- **Metrics** (`metrics()` overall; `source_metrics()` restricted to labels/hits of one source):
  | Name | Over | Definition |
  |---|---|---|
  | `questions` | all scored | count (off-topic included) |
  | `hit_rate` | on-topic | share with at least 1 relevant hit |
  | `recall` | on-topic | mean `label_recall` |
  | `mrr` | on-topic | mean `1/first_relevant_rank` (0 when none) |
  | `noise` | all hits | share of returned hits that are not relevant |
  | `offtopic_hits` | off-topic | mean hits returned per off-topic question (ideal: 0) |
  | `cites_expected` | on-topic, answered | share true |
  | `invalid_citations` | answered | share with at least one invalid citation |
  | `not_covered` | off-topic, answered | share true |
  | `verdict_ok` | with verdict, answered | share true |
  | `answer_errors` | answered | count of `error` set |
  Rates with an empty denominator are `None` and print as `-`. Answer metrics are omitted
  (not `None`) when `--answers` wasn't used. Per source: `hit_rate`/`recall`/`mrr` only over
  questions with a label of that source (MRR uses the rank within that source's hits), `noise`
  over that source's hits.
- `format_report`: ASCII only (no `·`, `—`, `→`; titles from the index pass through
  `encode("ascii", "replace")`). Layout:
  ```
  Eval: 40 questions (35 on-topic, 5 off-topic), k=4 per source, sources: rulebook, card_text, card_rulings

  overall        hit_rate 0.83  recall 0.71  mrr 0.62  noise 0.88  offtopic_hits 12.0
  rulebook       hit_rate 0.90  recall 0.78  mrr 0.70  noise 0.71
  card_text      hit_rate 0.83  recall 0.83  mrr 0.75  noise 0.92
  card_rulings   hit_rate 0.75  recall 0.75  mrr 0.75  noise 0.97

  answers        cites_expected 0.80  invalid_citations 0.00  not_covered 1.00  verdict_ok 0.75  errors 0

  Misses (no relevant hit):
    trap-chain-speed   expected [rulebook] SPELL SPEED; got rulebook: Counter Trap Cards, Trap Cards, ...
  Answer check failures:
    trap-set-same-turn verdict expected no, got yes: "Yes, but only if a card or effect..."
  Skipped (no labels in the selected sources): a, b
  ```
  `verbose=True` also lists every question with its hits and relevance marks.
- `report_to_json`: `{"meta": {...}, "metrics": {...}, "source_metrics": {...}, "questions": [...]}`
  where each question entry merges its retrieval result and answer check. `meta` comes from the
  CLI: `questions_file`, `per_source`, `sources`, `embed_model`, `llm_provider`, `llm_model_requested`,
  `llm_models_reported` (sorted unique `AnswerCheck.model` values), `git_commit`, `created_at` (UTC ISO).

### `src/yugioh_rag/cli.py` (change)
```
yugioh-rag eval [--questions PATH] [--k N] [--source S]... [--answers] [--out FILE] [--verbose]
```
- `--questions` default `eval/questions.jsonl` (relative to the working directory, like `.env`).
  `--k` and `--source` reuse `_add_retrieval_options`.
- Order (cheapest failure first):
  1. Load questions; `FileNotFoundError`/`ValueError` -> stderr, exit 1.
  2. With `--answers`: `make_provider(settings)`; `LLMConfigError` -> stderr, exit 1.
  3. `_warn_if_stale(settings)`, build the `Retriever` with the same error handling as `search`
     (exit 1). Factor the try/except in `_make_answerer` into a `_load_retriever(settings) -> Retriever | None`
     helper and use it from `search`, `_make_answerer`, and `eval` (pure move, same messages).
  4. `validate_labels(questions, retriever.chunks)`; any errors -> print all to stderr, exit 1.
  5. `run_eval`, print `format_report`. `LLMAuthError` -> the existing auth message, exit 1.
  6. `--out`: create parent dirs, write `report_to_json(...)` with `indent=2`, `ensure_ascii=True`;
     print `Saved results to <path>`.
- `git_commit`: `subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
  text=True, timeout=5)`; any failure -> `None`.
- Exit 0 after a completed run, whatever the scores.
- Update the module docstring and parser description.

### Other files
- `.gitignore`: add `eval/runs/` (suggested `--out` location, e.g. `eval/runs/baseline.json`).
- `CLAUDE.md`: Commands gets `eval`; Architecture gets `evaluation.py` and `eval/questions.jsonl`.

### Data flow
```
questions.jsonl -> load_questions -> validate_labels(retriever.chunks)
  -> per question: Retriever.search -> score_retrieval
                   [--answers] Answerer.answer -> check_answer
  -> EvalReport -> format_report (stdout) / report_to_json (--out)
```

## Edge cases
| Case | Behavior |
|---|---|
| Questions file missing | Exit 1: `No questions file at <path>.` |
| Malformed line / duplicate id / unknown key / bad verdict | Exit 1 with `path:line: reason` |
| Empty questions file | Exit 1: no questions |
| Label title not in index | Exit 1 listing every bad label with close matches; no searches run |
| Title with PDF glyph issue (`PLAYER�S`) | Matches `Player's` via `normalize_title` |
| Off-topic question (`expected: []`) | Excluded from hit_rate/recall/mrr; all its hits count as noise |
| `verdict` on off-topic question | Load error |
| `--source` excludes all labels of a question | Question skipped and listed |
| `--source` filter + off-topic question | Still scored (hits from the selected sources only) |
| Rate with no qualifying questions | `None`, printed as `-` |
| Index missing / model mismatch / stale | Same messages and exit codes as `search` |
| `--answers` without `LLM_API_KEY` | Exit 1 with the `.env` hint before loading the index |
| `LLMAuthError` mid-run | Auth message, exit 1, no `--out` file written |
| Other `LLMError` on one question | Recorded as `error`, counted in `answer_errors`, run continues |
| Retrieval returns no hits | Answer is `NO_CONTEXT_ANSWER`; counts as not covered |
| Answer starts with Markdown (`**No.**`) | `leading_verdict` strips it -> `no` |
| Non-ASCII title or answer text in output | Replaced with `?` on stdout; JSON uses `\u` escapes |
| `--out` parent dir missing | Created |
| `git` not available | `git_commit: null` |

## Steps
Branch `feat/eval` (already created from `main`). Run the full check after each step.

1. **`Retriever.chunks`.** Add the property. Test in `tests/retrieval/test_search.py` (or the
   existing retriever test file): returns every indexed chunk.
2. **Question loading + normalization.** `evaluation.py`: dataclasses, `load_questions`,
   `normalize_title`, `validate_labels`. Tests in `tests/test_evaluation.py`: valid file, every
   load error with its line number, BOM, blank lines, the `PLAYER�S` normalization, validation
   messages with close matches.
3. **Retrieval scoring + metrics.** `score_retrieval`, `run_eval` (no answerer), `metrics`,
   `source_metrics`. Tests with a `FakeSearcher` returning hand-built `Hit`s: hand-computed
   hit_rate/recall/MRR/noise/offtopic_hits, per-source MRR rank, `--source` dropping labels
   and skipping, empty denominators -> `None`.
4. **Answer checks.** `leading_verdict`, `says_not_covered`, `check_answer`, answerer path in
   `run_eval`. Tests with the `FakeProvider` pattern from `tests/test_answer.py`: "Yes, but..." ->
   yes, "**No.**" -> no, "You cannot..." -> no, other openings -> None; not-covered phrasings and
   `NO_CONTEXT_ANSWER`; cites_expected; invalid citations; `LLMError` recorded and run continues;
   `LLMAuthError` propagates; answer metrics.
5. **Report output.** `format_report` and `report_to_json`. Tests: the output is pure ASCII
   (`text.isascii()`), `-` for `None`, misses and answer failures listed, answers block only
   with answers, JSON round-trips through `json.dumps(..., ensure_ascii=True)`.
6. **CLI.** `_load_retriever` refactor (existing `search`/`ask`/`chat` tests must pass unchanged),
   then `eval`. Tests in `tests/test_cli_eval.py` with the `FakeRetriever` pattern and a
   monkeypatched `make_provider`: happy path, `--out` file contents and meta, missing/malformed
   questions file exit 1, bad label exit 1 without searching, `--answers` without key exits 1
   before building the retriever, auth error exit 1 with no `--out` file, `--source`/`--k` passed
   through, exit 0 on bad scores.
7. **Question set.** Draft `eval/questions.jsonl` with ~40 questions from the real index:
   ~20 rulebook (summoning methods, Spell/Trap types, phases, Damage Step, chains, spell speed),
   ~8 card_rulings (the 8 cards that have rulings: "A Case for K9", "Infernoble Arms - Almace",
   "Raise Moon" the City that Never Sleeps, 3-Hump Lacooda, 7, 7 Completed, Ash Blossom & Joyous
   Spring, Called by the Grave), ~6 card_text (cards without rulings; "what does X do"), ~5 off-topic
   (pizza, chess, weather...). ~8 should carry a `verdict` (include the Trap-same-turn question as
   `no`). Read the chunk text before labeling; put doubts in `notes`. Run
   `uv run yugioh-rag eval` until labels validate. **Then stop and ask the user to review the file**
   (especially rulings questions and verdicts) before step 8.
8. **Baseline + docs.** After the user's review:
   `uv run yugioh-rag eval --out eval/runs/baseline.json` and
   `uv run yugioh-rag eval --answers --out eval/runs/baseline-answers.json`. Paste both summaries
   into the PR description. Update `CLAUDE.md` and `.gitignore`.

## Verification
- Full check, must pass: `uv run ruff check . && uv run mypy && uv run pytest -q`
- No network in tests: fake searcher, retriever, and provider only.
- Manual (needs `data/index/`; `--answers` needs `LLM_API_KEY` in `.env`, ~40 calls, well under $0.05):
  - `uv run yugioh-rag eval` -> table prints, exit 0, `card_rulings` noise is high (expected ~0.9+,
    the filler problem), `offtopic_hits` is 12.0.
  - `uv run yugioh-rag eval --source rulebook` -> only rulebook rows; card questions listed as skipped.
  - `uv run yugioh-rag eval --answers` -> answers row appears; `trap-set-same-turn` is listed under
    answer check failures if the model still says "Yes, but...".
  - `uv run yugioh-rag eval --out eval/runs/baseline.json` -> file exists, `meta.llm_model_requested`
    and `meta.git_commit` filled; `git status` does not show `eval/runs/`.
  - `uv run yugioh-rag eval | cat` -> no `?`/`�` garbling in the table's own characters.
  - Change one label's title to a typo -> exit 1 with a "did you mean" suggestion.
