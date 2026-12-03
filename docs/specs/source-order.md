# Spec: Merge hits by source priority, not by cross-source RRF score

## Goal
`Retriever.search` picks each source's hits by RRF fusion of vector and BM25 rankings computed
**inside that source**, then merges all sources into one list sorted by
`(not name_match, -score, chunk.id)`. Those RRF scores aren't comparable across sources: every
source's top hit scores about `2/61`, whatever its relevance. So the cross-source order is close
to arbitrary. An off-topic rulings chunk that tops its own source (Chain Summoning, Retort,
Multiple Destruction, Djinn of Rituals) can land above the right rulebook section. A named card's
text and rulings also trade places at random.

The merged order matters twice: it is the source numbering in the LLM prompt (`answer.format_context`),
and it is what MRR measures. Since #10 added 10k rulings chunks, MRR on the 49 original questions
fell from 0.857 to 0.818, and #11 left it there.

Fix: merge by a fixed source priority. Named-card hits first, as today, then
**rulebook → card_rulings → card_text**, and RRF order within each source. Selection doesn't
change: the same hits come back, in a different order.

## Measurements behind the decision
Re-ordering the stored hits of `eval/runs/named-after.json` (59 questions, 54 on-topic). Only
order changes, so hit_rate and recall can't move:

| Merge order | MRR all | MRR existing 49 | rank 1 |
|---|---|---|---|
| today: named first, then RRF score | 0.814 | 0.818 | 36/54 |
| **named first, then rulebook → card_rulings → card_text, RRF within** | **0.896** | **0.884** | **44/54** |
| named first, round-robin rulebook/card_rulings/card_text | 0.873 | 0.860 | 44/54 |
| named first, then rulebook → card_text → card_rulings | 0.746 | 0.827 | 30/54 |
| named first, then cosine distance | 0.788 | 0.763 | 37/54 |
| cosine distance only | 0.779 | 0.752 | 36/54 |

- Distance isn't comparable across sources either: card chunks sit closer to questions than
  rulebook sections do, so distance order sinks rulebook questions (`set-spell-same-turn` 2 → 8,
  `holdout-xyz-face-down-material` 2 → 10).
- Source priority improves 11 questions and makes none worse: `normal-summon-once`,
  `starting-life-points`, `holdout-ritual-tribute-source` (2 → 1), `chain-to-summon` (3 → 2),
  `respond-to-counter-trap` (9 → 5), `holdout-quick-effect-opponent-turn` (3 → 2), and five
  named-card questions whose rulings label now comes before the card text (`ash-damage-step`,
  `ash-gold-sarcophagus`, `rulings-droll-chain`, `rulings-ghost-belle-damage-step`,
  `rulings-torrential-face-down`).

## Decisions
From the interview:
- **Source priority**: `rulebook`, `card_rulings`, `card_text`. Not round-robin, not
  distance, not a calibrated score.

Not asked; following from the above:
- Named hits stay first, as today (`docs/specs/card-names.md`). Within the named group the same
  priority applies, so a named card's rulings come before its text.
- Within one source, order stays `(-score, chunk.id)`. Selection, `Hit` fields, the cutoff and
  name matching are untouched.
- The priority is one module constant, `MERGE_ORDER`, next to `DEFAULT_PER_SOURCE`. No env var or
  CLI flag. It's a design choice measured by eval, not a user setting.

## Out of scope
- **Order within the rulebook** (`set-spell-same-turn`, `first-turn-battle`,
  `holdout-xyz-face-down-material`, `respond-to-counter-trap` and the rulebook part of
  `chain-to-summon` and `holdout-quick-effect-opponent-turn`): another rulebook section outranks
  the labeled one. That's a ranking problem inside one source.
- **Named questions labeled only with card text** (`pot-of-greed`, `monster-reborn`,
  `infinite-impermanence-hand`): with rulings before text they stay at rank 2–5. The rulings
  chunks don't answer these questions (checked in #10), so relabeling would be wrong, and putting
  card text first loses more elsewhere (0.746).
- `rulings-book-of-moon-sakuretsu`: two named cards in the same source; Sakuretsu Armor's rulings
  come first. Order within one source is unchanged.
- Dropping off-topic hits (the cutoff, k), prompt changes, reranking.

## Design

### `src/yugioh_rag/retrieval/search.py`
```python
# Order of sources in the merged hit list (after named-card hits). RRF scores are per source and
# not comparable across sources, so sources are grouped; see docs/specs/source-order.md.
MERGE_ORDER: tuple[Source, ...] = ("rulebook", "card_rulings", "card_text")
_MERGE_RANK = {source: i for i, source in enumerate(MERGE_ORDER)}
```
- The final sort becomes
  `hits.sort(key=lambda h: (not h.name_match, _MERGE_RANK[h.chunk.source], -h.score, h.chunk.id))`.
- An import-time check (or a test) that `MERGE_ORDER` holds every source in `SOURCES` exactly
  once, so a future source can't go missing.
- Update the `search` docstring: "named-card hits first, then by source (`MERGE_ORDER`), then by
  RRF score within a source".

### Nothing else changes in code
`answer.py`, `evaluation.py`, `cli.py` keep consuming the list in the order they get it. `search`
output, `ask`/`chat` source numbers and eval ranks follow the new order.

### Docs
- `CLAUDE.md` Stack: add "merged by source (rulebook, card_rulings, card_text) after named-card
  hits" to the retrieval sentence.

## Edge cases
| Case | Behavior |
|---|---|
| `--source` with one source | order within it unchanged (score, then id) |
| `--source card_text card_rulings` | rulings before text |
| Named hits in both card sources | named card_rulings, then named card_text, then unnamed rulebook ... |
| Named hits only in card_text | named card_text first, then rulebook, card_rulings, card_text |
| Question with no hits in a source | that group is just empty |
| Every hit cut by the distance cutoff | `[]`, unchanged |
| Ties within a source | by chunk id, unchanged |

## Steps
1. Branch from `main`: `git checkout -b feat/source-order`. Commit this spec first.
2. **Tests first** in `tests/retrieval/test_retriever.py`, confirming they fail on today's code:
   - unnamed search over all sources: hits grouped in `MERGE_ORDER`, and `(-score, id)` order
     within each group.
   - named search where the card has text and rulings: named card_rulings hits, then named
     card_text, then the unnamed groups in `MERGE_ORDER`.
   - `MERGE_ORDER` covers `SOURCES` exactly once.
   - `test_results_sorted_by_score_with_deterministic_ties` encodes the old cross-source rule.
     **Change it on purpose** to assert the new key
     `(_MERGE_RANK[source], -score, id)` and determinism across two calls. Don't delete it.
     Its tie-break-by-id part stays.
   - The existing single-source order checks (`test_named_hits_keep_global_scores_and_order`) stay
     as they are.
3. Implement (`search.py`). Full check: `uv run ruff check . && uv run mypy && uv run pytest -q`.
   Commit `feat: merge hits by source priority`.
4. **Eval** (no rebuild needed): `uv run yugioh-rag eval --out eval/runs/source-order.json`,
   then `eval --answers --out eval/runs/source-order-answers-1.json` and `-2.json`. Compare with
   `named-after.json` and `named-after-answers-{1,2}.json`. If a target misses, stop and report;
   don't tune anything else in this spec.
5. Docs line in `CLAUDE.md`; commit `docs: note source merge order`. Full check again.

## Targets
Retrieval (`eval`), compared with `eval/runs/named-after.json`:
- MRR overall ≥ 0.89 and existing 49 ≥ 0.88 (simulated 0.896 / 0.884).
- No question's `first_relevant_rank` gets worse; at least 44/54 at rank 1.
- hit_rate 1.00, recall 0.981, evidence 13/13, `offtopic_hits` 1.4: all unchanged (same hit sets).

Answers (`eval --answers`, two runs). The prompt's source order changes, so this is the real gate:
- `cites_expected` ≥ 0.97, `invalid_citations` 0.00, `not_covered` 1.00, `verdict_ok` ≥ 0.95
  in each run (today 1.00 / 1.00 / 1.00 / 1.00 in both runs).
- No question that passed its answer checks in both `named-after-answers` runs fails in both
  new runs.

## Verification
```
uv run ruff check . && uv run mypy && uv run pytest -q
uv run yugioh-rag search "How many Life Points does each player start a Duel with?"
        # first hit is [rulebook] Let the Duel Begin!, before the Multiple Destruction rulings
uv run yugioh-rag search "Can Ash Blossom & Joyous Spring be activated during the Damage Step?"
        # named Ash rulings hits first, then Ash card text
uv run yugioh-rag eval --out eval/runs/source-order.json                 # MRR >= 0.89
uv run yugioh-rag eval --answers --out eval/runs/source-order-answers-1.json
uv run yugioh-rag eval --answers --out eval/runs/source-order-answers-2.json
```
