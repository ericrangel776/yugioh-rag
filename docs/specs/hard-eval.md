# Spec: Harder held-out eval set (`eval/hard.jsonl`)

## Goal
The main eval set (`eval/questions.jsonl`, 59 questions) is at its ceiling: hit rate 1.00, recall
0.98, MRR 0.90, evidence 13/13, and every answer check 1.00. A retrieval or prompt change can't show a
gain on it any more. Add a second, **harder** hand-labeled set and record a baseline on it, so the
next specs have something to measure against. This spec changes no retrieval, prompt or eval code.

## Out of scope
- Any change to `src/`. The set uses the existing format and `eval --questions PATH`.
- Fixing what the baseline shows. The misses go into the next spec (likely card nicknames).
- Per-category metrics in the report. The category is in each question's `notes`. The Result
  section below groups the verbose output by hand. If that turns out to be needed in code, that's a
  separate change.
- Editing `eval/questions.jsonl` or `eval/followups.jsonl`.

## Decisions
- **Same format** as `eval/questions.jsonl` (`id, question, expected, verdict, notes, evidence`),
  so `load_questions`, `validate_labels`, `validate_evidence` and both reports work unchanged.
  The loader rejects unknown keys, so the category is the first word of `notes`
  (`[two-card]`, `[ruling+rulebook]`, `[timing]`, `[nickname]`, `[beginner]`).
- **No overlap** with the main set: no question asks about a card or ruling the main set already
  asks about. A test checks that the two sets share no ids.
- **Held out and frozen.** The labels are reviewed by the user before any eval run on the set. After
  that, no question or label is edited, added or removed because of results. A later set can be
  added as a new file.
- **No difficulty target.** The baseline is recorded as it comes out, even if it is high.

## The set (~30 questions)
| category | count | what makes it hard |
|---|---|---|
| `two-card` | 8 | Two cards named; the answer is one Q&A ruling buried in a long rulings page. Each has `evidence`, so the right chunk of that card must be retrieved, not just any chunk with the title. |
| `ruling+rulebook` | 6 | The answer needs a card ruling and a rulebook section (labels in both sources). |
| `timing` | 6 | Chain and timing edge cases (missing the timing, simultaneous effects, Damage Step limits), worded without the rulebook's exact terms. |
| `nickname` | 6 | Cards called by community nicknames, abbreviations or typos ("Imperm", "Veiler", "MST"). Card-name matching is exact today (`retrieval/card_names.py`). |
| `beginner` | 4 | Plain wording with no game terms ("can I attack straight away with the monster I just played?"). |

About half have a `verdict`. Off-topic questions are not repeated here (the main set covers them).

### Labeling rules
- Every label is a `(source, title)` that `validate_labels` accepts, and the answering sentence is
  quoted in `notes`, found in `data/processed/chunks.jsonl`, never written from memory.
- Label only titles whose chunks contain the answer. A card named in the question whose page
  doesn't hold the ruling is not labeled, so recall isn't penalized for it.
- `evidence` snippets are copied from the chunk text (short, distinctive, inside one chunk), so
  `validate_evidence` passes.
- Rulings come from Yugipedia's OCG/TCG pages as indexed. If they disagree, the question is dropped.

## Baseline runs (after the user's review, once)
1. `uv run yugioh-rag eval --questions eval/hard.jsonl --verbose --out eval/runs/hard-retrieval.json`
2. `uv run yugioh-rag eval --questions eval/hard.jsonl --answers --out eval/runs/hard-answers-1.json`,
   then again as `hard-answers-2.json` (the LLM isn't deterministic; about 30 calls per run).
3. `uv run yugioh-rag eval` still gives hit 1.00 / recall 0.98 / MRR 0.90 / evidence 13/13.

Results go in "Result" below (overall, per category, list of misses), and a short subsection
in the README's Evaluation section.

## Edge cases
| case | handling |
|---|---|
| A label title doesn't match a chunk | `eval` exits with the validation error; fix before the freeze |
| An evidence snippet spans two chunks | `validate_evidence` fails; pick a snippet inside one chunk |
| A question turns out to be wrong after the freeze | Not edited. Noted in Result and fixed in a new set |

## Steps
1. This spec.
2. Draft `eval/hard.jsonl`; check it loads and validates (`load_questions`, `validate_labels`,
   `validate_evidence` against the chunks), without running retrieval on it.
3. **User review** of questions and labels. Freeze.
4. Test in `tests/test_evaluation.py`: both committed question files load, and their ids don't overlap.
5. Baseline runs, Result section, README, `CLAUDE.md`.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q`
- `eval --questions eval/hard.jsonl` exits 0 (no label or evidence errors).
- The main set's numbers are unchanged.

## Result
Not run yet.
