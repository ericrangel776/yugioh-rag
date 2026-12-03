# Spec: Split rulebook sections at sub-headings (measured; **not adopted**)

## Goal
Two rulebook questions miss rank 1 because ingestion files the answer under the wrong section
title (`docs/specs/rulebook-rerank.md`, "Not ranking problems"):
- `set-spell-same-turn`: the box "The Difference between Set Spell Cards and Set Trap Cards" ends
  up in **Counter Trap Cards**.
- `chain-to-summon`: "Actions which cannot be Chained to" (from "5 Other Rules") ends up in
  **TURN PLAYER'S PRIORITY**, together with about ten other unrelated rules.

The idea was to detect those sub-headings in `ingestion/rulebook.py` so each gets its own section.
Measured first, as for the reranker. The split makes retrieval worse, so it is **not adopted**
(decided with the user, 2026-12-03). This file records why.

## Why the parser misses them
`is_heading_style` accepts 9–10.5pt MatrixExtraBold, 13pt+ MatrixBold and Belwe Bold. The
sub-headings use smaller styles:

| style | real sub-headings | also used for |
|---|---|---|
| MatrixExtraBold 8pt | 22: the "5 Other Rules" items (Forbidden & Limited Cards, Monster Tokens, Public Knowledge, 0 ATK monsters, Rules vs. Card Effects, Counters, Actions which cannot be Chained to, Xyz Materials, Leaves the Field, ...), Battle Phase steps (Start/Battle/Damage/End Step), page-4 items (Coin, Dice, Counters, Calculator, Card Sleeves, Monster Tokens) | turn-flow diagram labels (one false "Battle Phase" section, 27 chars), dotted-leader lines (filtered by `..`), a URL |
| MatrixBold 8pt | box titles: The Difference between Set Spell Cards and Set Trap Cards, Replay Rules during the Battle Step, Limitations on Activating Cards, Spell Speed 1/2/3, How a Chain Works, ... | whole intro paragraphs (Pendulum, Xyz, Synchro, Fusion and Ritual pages), bullet lists, card names |

MatrixBold 8pt can't be told apart from bold body text by style, so `set-spell-same-turn` isn't
reachable this way at all.

## Measurement
Patched `is_heading_style` to also accept MatrixExtraBold 7.5–8.5pt (at least 3 letters, no `,`,
`www.` or `..`). Real PDF, edition 10. Rulebook chunks went from 81 to 96 (60 → 82 sections).
Then a rulebook-only Chroma index was built in a scratch directory with the same embedder. Per-source
BM25 and vector rankings only see rulebook chunks, so rulebook ranks match the full index.
Settings: k=5, cutoff 0.30.

Labels whose text moved were relabeled to follow it: `chain-to-summon` → "Actions which cannot be
Chained to", `deck-size-and-copies` → "Forbidden & Limited Cards", `token-xyz-material` →
"Monster Tokens".

| | rulebook MRR | rest / holdout | hit | at 1 | off-topic hits |
|---|---|---|---|---|---|
| today | 0.882 | 0.895 / 0.833 | 28/28 | 22 | 0.2 |
| ExtraBold 8pt split | **0.812** | 0.845 / 0.694 | 27/28 | 20 | 0.2 |

Changes: `first-turn-battle` 2 → 4, `respond-to-counter-trap` 5 → **out of top 5**,
`chain-to-summon` 2 → 3 (even with the new label), `equal-atk-battle` 1 → 2,
`holdout-quick-effect-opponent-turn` 2 → 3, `holdout-xyz-face-down-material` 2 → 3,
`holdout-equip-leaves-field` 1 → 2. Nothing improved.

## Why it hurts
Short, focused sections are strong matches for both the vector and the BM25 ranking, and they
crowd out the longer labeled ones:
- "0 ATK monsters" (146 chars, distance 0.104) beats DETERMINING DAMAGE for `equal-atk-battle`.
- "Leaves the Field" (about monster effects) beats Equip Spell Cards for
  `holdout-equip-leaves-field`.
- "Start Step" outranks Battle Phase for `first-turn-battle`. It does say the first player can't
  attack, so a label for it would be defensible. Even then the question only goes from 2 to 2.
- `chain-to-summon`: "When multiple cards are activated simultaneously" sits between the chain
  sections and the right answer.

## Not tried (for a later attempt)
- Keeping the parent title as context in each sub-section, e.g.
  "TURN PLAYER'S PRIORITY: Actions which cannot be Chained to".
- A minimum section size that merges short sub-sections back.
- Using sub-headings only as citation metadata (better titles in answers, no ranking change).

Any of these should be measured the same way. On 28 rulebook questions, a one-question change
moves MRR by about 0.02–0.04, so a larger rulebook question set should come first.

## Decision
Not adopted; no code change. Rulebook MRR stays 0.882 and overall MRR 0.896, and both answer runs
score 1.00 on every check (`eval/runs/source-order-answers-{1,2}.json`). The rulebook-ordering
thread is closed for now.
