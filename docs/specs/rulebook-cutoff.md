# Spec: Rulebook cutoff (round 3, spec 1)

## Goal
Three dev questions miss because the right rulebook section is the top rulebook hit but sits just
past the 0.30 distance cutoff, so it is dropped: `lockbox-beginner-mix-pile` (0.315),
`lb2-beginner-both-zero-health` (0.317) and `lb2-beginner-zero-strength-fight` (0.303). The web
demo hit the same case: "What happens if both players reach 0 LP at the same time?" gets no
rulebook hit at all, because "Let the Duel Begin!" ranks #1 at 0.322. Give the **top rulebook hit
a slightly looser cutoff** so these come back, without letting off-topic questions through.

This is lead 1 of `round-3.md`. Lockbox-3 was sealed first (`c7afb82`, before this spec's first
commit).

## Measurements behind the decision
Measured 2026-12-06 at `d72d9a3` with no cutoff: every question in the main set and the three dev
sets, rulebook only, default k=5. "Top" means the first rulebook hit in RRF order, which is the
one `Retriever.search` would keep first. Scratchpad scripts `rulebook_dist.py` and
`rescue_check.py`, not committed.

Questions whose top rulebook hit lies between 0.30 and 0.34:

| distance | question | top rulebook hit | labeled? |
|---|---|---|---|
| 0.3003 | hard `ash-maxx-c` | TURN PLAYER'S PRIORITY | no rulebook label |
| 0.3013 | main `ash-damage-step` | DAMAGE STEP RULES | no rulebook label |
| 0.3025 | lb2 `lb2-beginner-zero-strength-fight` | TURN PLAYER'S PRIORITY | **yes** |
| 0.3052 | main `rulings-ghost-belle-damage-step` | DAMAGE STEP RULES | no rulebook label |
| 0.3112 | lb1 `lockbox-nickname-super-poly-solemn` | WHAT IS A CHAIN? | no rulebook label |
| 0.3151 | lb1 `lockbox-beginner-mix-pile` | THE GAME MAT | **yes** |
| 0.3168 | lb2 `lb2-beginner-both-zero-health` | Let the Duel Begin! | **yes** |
| 0.322 | demo "both players reach 0 LP" | Let the Duel Begin! | (not in a set) |
| 0.3223 | main `tribute-not-destroyed` | Glossary | **yes** |
| 0.3247 | hard `nickname-ash-reasoning` | Trigger Effect | no rulebook label |
| **0.3302** | main `offtopic-chess` (off-topic) | Counter Trap Cards | - |
| 0.3382 | main `raise-moon-protection-chain` | EXAMPLE OF A CHAIN | no rulebook label |

Off-topic questions, top rulebook hit: mtg-mulligan 0.286 (already kept today, part of the 1.40
baseline), chess 0.330, pokemon 0.372, pizza 0.572, weather 0.587.

- Every labeled case past 0.30 that has its chunk at the top is at or below 0.3223. The nearest
  off-topic top hit is chess at 0.3302. A limit of **0.325** sits between them.
- A plain rulebook threshold of 0.325 would also keep the mtg-mulligan question's #2 (0.304) and
  raise main `offtopic_hits`. Loosening only the **top** hit does not: mtg's top hit already
  passes, and no off-topic top hit is at or below 0.325.
- The rule also adds a top rulebook hit to 5 on-topic questions with no rulebook label (the
  "no rulebook label" rows up to 0.3247). Most of those sections are on topic (DAMAGE STEP RULES
  for Damage Step questions), but they count as noise and could change an answer. The answer runs
  in the gate cover that.
- Considered and not chosen: also requiring the top hit to be BM25 #1 (an "on-topic test"). It
  would drop `zero-strength-fight` (BM25 #5) and only matters for chess, which 0.325 already
  excludes.

## Decisions
- **The top rulebook hit gets a 0.025 margin over the cutoff**: kept if its distance is at most
  `max_distance + 0.025` (0.325 at the default 0.30). Every other hit, and every card hit, keeps
  the plain cutoff.
- A margin, not a fixed number, so `--max-distance X` still moves everything together, and
  `--max-distance off` still disables every cutoff.
- A **constant** `TOP_RULEBOOK_MARGIN = 0.025` in `retrieval/search.py`, plus a `Retriever`
  keyword argument with that default (tests set it). No env var, no CLI flag, no `config.py`
  change.
- Overfit note: 0.325 is chosen from the dev data, with 0.005 of room to chess. Lockbox-3, sealed
  before this spec, is the check on that.

## Out of scope
- Card-source cutoffs, k, name matching, `plain_words.py`, chunking, prompts (later specs).
- Recovering questions whose labeled chunk is not the top rulebook hit (`beginner-no-cards-left`,
  `lockbox-beginner-starting-hand`: spec 2).
- Any change to a frozen eval set.

## Design
- `src/yugioh_rag/retrieval/search.py`:
  - `TOP_RULEBOOK_MARGIN = 0.025` with a comment pointing to this spec.
  - `Retriever.__init__(..., top_rulebook_margin: float = TOP_RULEBOOK_MARGIN)`. A negative or NaN
    margin raises `ValueError`.
  - In `search`, for the rulebook source when no card is named (rulebook hits are never
    name-matched, so always): the first id in `top` uses
    `limit + self._top_rulebook_margin`. All other ids use `limit`. `limit is None` keeps
    everything, as now.
  - The `max_distance` property docstring mentions the margin.
- `CLAUDE.md` Stack line and README "How it works" / settings note: one sentence each on the
  margin.
- No index, chunk, label, config or CLI change.

## Edge cases
- **`--source card_text` / `card_rulings` only:** no rulebook list, no change.
- **Top rulebook hit passes the plain cutoff:** unchanged. The margin can only add the top hit;
  it never adds a second rulebook hit.
- **Top rulebook hit past the margin, a lower one within 0.30:** the lower one is kept as now,
  the top one is not.
- **Plain-word expansion** (`plain_words.py`): the rulebook distance is computed from the
  expanded query, as today; the margin applies to that distance.
- **`--max-distance off`:** no cutoff anywhere (margin unused).
- **Ties:** "top" is `top[0]`, the existing RRF order with the id tiebreak, so it is deterministic.

## Tests (`tests/retrieval/test_retriever.py`, fake embedder)
- The top rulebook hit just past the cutoff but within the margin is kept; the second hit at the
  same kind of distance is dropped.
- The top rulebook hit past cutoff + margin is dropped.
- Card hits get no margin (a card hit just past the cutoff is dropped).
- `top_rulebook_margin=0` gives today's behavior.
- A negative margin raises `ValueError`.
- `max_distance=None` still returns the full quota.
- Existing cutoff tests that pin exact cutoff behavior pass `top_rulebook_margin=0` where the
  margin would change what they test, and keep their assertions.

## Gate (fixed before any run)
Runs at this branch's code, default settings, named `r3-cutoff-*`. Baselines are the round-3
baseline (`round-3.md`).

1. **Boundary cases:** at least 2 of `lockbox-beginner-mix-pile`, `lb2-beginner-both-zero-health`,
   `lb2-beginner-zero-strength-fight` are hits in the retrieval runs.
2. **Main set retrieval:** hit 1.00, recall ≥ 0.98, MRR ≥ 0.90, evidence 13/13,
   `offtopic_hits` ≤ 1.40.
3. **Main set answers (1 run):** every answer check 1.00, including `not_covered`.
4. **Per-set retrieval:** no set's hit count drops by more than one question from the baseline
   (hard 33/34, lockbox 12/14, lockbox-2 9/12), and hard stays at 33/34.
5. **Dev answers (2 runs each on hard, lockbox, lockbox-2), in both runs:** pooled verdict
   ≥ 40/49 (the lower baseline run), hard verdict ≥ 26/28, pooled cites ≥ 54/60, invalid
   citations 0.
6. **Follow-ups:** replaying `eval/runs/followups-1.json` and `-2.json` gives 13/13 in both.
7. **Speed:** retrieval stays within 1 s per question (the change adds no embedding call).

All 7 must hold. A miss counts toward D3 and the change is reverted on this branch. A3 progress
(the round's finish line) is reported in the Result but is not this spec's gate.

## Steps
1. Commit this spec (`docs: spec rulebook cutoff (round 3, spec 1)`) before any code or run.
2. Code + tests from Design. Full check. Commit.
3. Runs: retrieval on main, hard, lockbox, lockbox-2; main answers once; answers twice on each
   dev set; follow-up replay; pooled numbers with `pool.py`.
4. Result section here (gate table, per-question changes, A3 progress), CLAUDE.md/README lines.
   Commit, PR.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q` after each code step (show output).
- `uv run pytest tests/retrieval/test_retriever.py -q -k "margin or cutoff"`.
- Retrieval: `uv run yugioh-rag eval --questions eval/<set>.jsonl --out eval/runs/r3-cutoff-<set>.json`
  and `uv run yugioh-rag eval --out eval/runs/r3-cutoff-main.json`.
- Answers: `... --answers --out eval/runs/r3-cutoff-<set>-answers-N.json` (N = 1, 2) and
  `eval --answers --out eval/runs/r3-cutoff-main-answers-1.json`.
- Demo spot check: `uv run yugioh-rag search "What happens if both players reach 0 LP at the same time?"`
  shows "Let the Duel Begin!".

## Result (2026-12-06, `cf31cee`): gate passed, kept
Runs `eval/runs/r3-cutoff-*` (gitignored), default settings, pooled with the scratchpad `pool.py`.

| # | gate | baseline | result | |
|---|---|---|---|---|
| 1 | boundary cases recovered | 0/3 | **3/3** | pass |
| 2 | main retrieval: hit, recall, MRR, evidence, `offtopic_hits` | 1.00, 0.98, 0.90, 13/13, 1.40 | 1.00, 0.98, 0.90, 13/13, **1.40** | pass |
| 3 | main answers (1 run): cites, invalid, `not_covered`, verdict | all 1.00 / 0.00 | all 1.00 / 0.00, 0 errors | pass |
| 4 | per-set hit (hard, lockbox, lockbox-2) | 33, 12, 9 | 33, **13**, **11** | pass |
| 5 | pooled verdict, run 1 / run 2 (≥ 40/49) | 41, 40 | **43, 43** | pass |
| 5 | hard verdict (≥ 26/28) | 26, 26 | 26, 26 | pass |
| 5 | pooled cites (≥ 54/60), invalid | 54, 0 | **57**, 0 (both runs) | pass |
| 6 | follow-up replay | 13/13, 13/13 | 13/13, 13/13 | pass |
| 7 | retrieval time per question | < 1 s | mean 0.37-0.48 s, max 0.56-0.78 s (3 timings; margin 0 gives the same) | pass |

- Main MRR is 0.8963 both before and after (printed 0.90); main retrieval did not change at all.
  `tribute-not-destroyed` was already a hit through its other label.
- Retrieval changed for exactly the 3 boundary questions (miss -> hit). No question lost a hit.
- Verdicts: `lockbox-beginner-mix-pile` and `lb2-beginner-zero-strength-fight` now get the
  expected verdict ("yes" and "no"; both were "no verdict" with no rulebook source), and
  `lockbox-magicians-circle-empty-deck` was right in both runs (it flipped in the baseline). The
  6 verdict misses left are all baseline misses: `droll-cost-refund`,
  `nickname-called-by-hand-copy`, `lb2-beginner-flip-hidden-strength` (PARTIAL),
  `lb2-beginner-stacked-underneath`, `lb2-super-poly-psychic-end-punisher` (PARTIAL),
  `lb2-branded-fusion-ash`. No new verdict miss.
- The demo question "What happens if both players reach 0 LP at the same time?" now gets
  "Let the Duel Begin!" (0.322) as its first source.

**A3 progress** (round finish line, not this gate), both runs alike:
| metric | baseline | now | target |
|---|---|---|---|
| beginner hit | 8/14 | **11/14** | ≥ 11/14 (met) |
| overall hit | 54/60 | **57/60** | ≥ 56/60 (met) |
| verdict | 41/49 | 43/49 | ≥ 44/49 (one short) |
| cites | 54/60 | 57/60 | ≥ 54/60 (met) |
| invalid | 0 | 0 | 0 (met) |
| hard alone | 0.97, 26/28 | 0.97, 26/28 | ≥ 0.97, ≥ 26/28 (met) |

B3 holds (main set, follow-up replay, speed). A3 is one verdict short, so round 3 continues with
spec 2 (beginner ranking) or spec 3 (verdict with the source present) before C3.
