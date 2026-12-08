# Spec: Cross-encoder reranking of rulebook hits (gated on measurement)

## Goal
After #12, 6 of the 28 rulebook-labeled eval questions don't have their labeled section first among
rulebook hits (rulebook MRR 0.882, 22/28 at rank 1). Three of those are real ranking errors, where
vector and BM25 disagree and fusion picks a section that is close in wording but wrong:

| question | labeled section at | above it |
|---|---|---|
| `first-turn-battle` | 2 | Draw Phase ("The player who goes first cannot draw") |
| `holdout-quick-effect-opponent-turn` | 2 | Trigger Effect (vector #1; Quick Effect is BM25 #1) |
| `respond-to-counter-trap` | 5 | Turn Player's Priority, Damage Step Rules, Counter Trap Cards, What Is a Chain? |

A cross-encoder reads the question and a section **together** and scores how well the section
answers it. That's the standard fix when bi-encoder similarity and keyword overlap both reward a
near-topic passage. Add an optional reranking step for rulebook hits, and **adopt a model only if
it clears the gate below**. The small models already measured don't.

## Not ranking problems (out of scope here)
- `set-spell-same-turn` and `chain-to-summon`: ingestion puts the answer under the wrong title. The
  "Difference between Set Spell Cards and Set Trap Cards" box sits under "Counter Trap Cards", and
  "Actions which cannot be Chained to" (from "5 Other Rules") sits under "TURN PLAYER'S PRIORITY".
  The fix is splitting rulebook chunks at those sub-headings, which is its own spec.
- `holdout-xyz-face-down-material`: "HOW TO XYZ SUMMON", ranked first, also answers it ("Xyz
  Materials should be face-up on your field"). It's a held-out question, so per
  `docs/specs/rulebook-chunk-size.md` its label is **not** edited after seeing results (decided in
  the interview). Its rank 2 is expected.

## Measurements so far (rulebook-labeled questions, k=5, 0.30 cutoff)
Candidates are the rulebook's fused RRF top N, reranked by the cross-encoder; the top 5 are kept
and the cutoff applied, as `search` does. "rrf+ce" adds the cross-encoder order as a third ranking
inside RRF instead of replacing the order. CPU, ms per query including candidate scoring.

| variant | MRR | rest / holdout | at 1 | better / worse | ms/q |
|---|---|---|---|---|---|
| today (fused RRF) | 0.882 | 0.895 / 0.833 | 22 | – | – |
| MiniLM-L-6 N=10 text | 0.851 | 0.833 / 0.917 | 21 | 4 / 5 | ~490 |
| MiniLM-L-6 N=10 title+text | 0.869 | 0.833 / 1.000 | 22 | 4 / 4 | ~510 |
| **jina-v1-tiny N=10 text** | **0.914** | 0.913 / 0.917 | **24** | **5 / 4** | ~480 |
| jina-v1-tiny N=10 title+text | 0.914 | 0.890 / 1.000 | 24 | 5 / 3 | ~520 |
| jina-v1-tiny N=10 text, rrf+ce | 0.881 | 0.871 / 0.917 | 22 | 2 / 2 | ~480 |
| N=20 (either model) | same or worse | | | | ~1,100–1,400 |

jina-tiny fixes all three ranking errors (`respond-to-counter-trap` 5 → 1) plus `chain-to-summon`
and `holdout-xyz-face-down-material`. It also **breaks** `normal-spell-in-chain` (1 → 4: it prefers
"Counter Trap Cards" and "Normal Trap Cards", which are on topic but don't say Normal Spells are Spell
Speed 1) and moves `equal-atk-battle`, `set-spell-same-turn` and `holdout-ritual-tribute-source`
down one rank. Its score margins are small (about 0.2). These are web-search (MS MARCO-style)
models; 5 better against 4 worse on 28 questions isn't evidence enough to adopt.

## Decisions
From the interview:
- Approach: **cross-encoder reranking** of rulebook candidates (not the sub-heading split, not RRF
  weights).
- Small models measured while writing the spec (downloads approved): result above.
- `holdout-xyz-face-down-material` keeps its label.

Not asked; stated as assumptions:
- **Gate first.** Step 1 measures two stronger models. Implementation (steps 2–5) runs only if one
  clears every gate condition. Otherwise the spec ends with a recorded negative result and nothing
  merges but the measurement notes.
- **Rulebook only.** Card sources keep their ranking (named cards are already ranked within the
  card; unnamed card hits come after the rulebook since #12).
- **Replace the order within the candidates** (not rrf+ce): rrf+ce gained nothing above.
- Reranking runs **before** the distance cutoff, on the fused top `RERANK_CANDIDATES = 10`. The
  cutoff still uses cosine distance, so which hits survive it doesn't depend on the reranker.
- Score the section **text** (the embedder also sees text only). Title+text is measured in step 1
  and adopted only if it beats text by the gate.
- Off by default until adopted. Once adopted, on by default with an off switch (see Design).

## Step 1: measurement gate (do this first)
Models, both in fastembed's supported list. **Ask the user before downloading** (~1.6 GB
together, into the gitignored `data/models/`; approved):
- `BAAI/bge-reranker-v2-m3-int8` (0.57 GB, Apache-2.0)
- `BAAI/bge-reranker-base` (1.04 GB, MIT)

Run the same simulation (`N=10`, text and title+text) and record the table above for each.
A model **passes** only if all of these hold:
1. Rulebook MRR ≥ 0.91 and at-rank-1 ≥ 24/28.
2. **No question drops by more than one rank, and at most 2 drop at all**
   (`normal-spell-in-chain` 1 → 4 fails this).
3. Holdout MRR (6 `holdout-` questions) ≥ 0.833 (today's), so the gain isn't only on questions
   seen while designing.
4. Added latency ≤ 1,000 ms per question on this machine (chat stays usable).
5. Off-topic rulebook hits per question don't rise (today 0.2).

If several models pass, pick the highest MRR, and on a tie the faster one. If none passes: record the
table in this spec under "Result", mark the spec **not adopted**, and stop. The next candidate is
then the sub-heading split.

## Design (only if a model passes)

### `src/yugioh_rag/retrieval/embed.py`
Only this module imports `fastembed` (CLAUDE.md convention), so the cross-encoder lives here too:
```python
class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...
    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class FastReranker:
    """fastembed TextCrossEncoder, loaded lazily; cache in data/models like FastEmbedder."""
```
Errors loading or running the model raise `EmbedderError`, as embedding errors do (the CLI already
reports those).

### `src/yugioh_rag/retrieval/search.py`
- `RERANK_SOURCES: tuple[Source, ...] = ("rulebook",)` and `RERANK_CANDIDATES = 10`.
- `Retriever(..., reranker: Reranker | None = None)`.
- In `search`, for a source in `RERANK_SOURCES` with no named hits: take the fused top
  `max(k, RERANK_CANDIDATES)`, score them with the reranker, order by score descending (ties by
  the fused order), keep `k`, then apply the cutoff as today.
- `Hit` gains `rerank_score: float | None = None` and `source_rank: int` (1-based position within
  its source after selection). The final sort becomes
  `(not name_match, _MERGE_RANK[source], source_rank)`. For sources without reranking,
  `source_rank` follows today's `(-score, id)` order, so their order is unchanged.
- `search` CLI output shows `ce <score>` when present.

### `src/yugioh_rag/config.py` and `cli.py`
- `rerank_model: str | None`. Env `YUGIOH_RAG_RERANK_MODEL` (default: the adopted model; `off`
  disables), parsed like `YUGIOH_RAG_MAX_DISTANCE`.
- `--no-rerank` on `search`, `ask`, `chat`, `eval`.
- `eval --out` meta records `rerank_model` (or `null`).

### Docs
`CLAUDE.md` Stack line (rulebook hits reranked by `<model>`; `--no-rerank`) and the env var in
`.env.example`.

## Edge cases
| Case | Behavior |
|---|---|
| Fewer rulebook candidates than N | rerank what there is |
| Reranker model missing/corrupt | `EmbedderError`, CLI prints it, exit 1 (like the embedder) |
| `--no-rerank` / `YUGIOH_RAG_RERANK_MODEL=off` | exactly today's behavior (test compares hits) |
| Equal cross-encoder scores | fused order breaks the tie |
| `--source card_text` only | reranker never called |
| Off-topic question | reranked like any other; cutoff by distance still decides what survives |

## Steps
1. Measurement gate (above). Stop here if no model passes.
2. Branch `feat/rulebook-rerank`. Tests first (fake `Reranker` scoring by a dict; no model in
   tests): reranked order within rulebook; `k` kept from N candidates; cutoff after reranking;
   other sources untouched; `source_rank` order; `--no-rerank` equals the old hits; reranker error
   → `EmbedderError`; config parsing (`off`, default, env). Then implement `embed.py`, `search.py`,
   `config.py`, `cli.py`. Full check. Commit `feat: rerank rulebook hits with a cross-encoder`.
3. Eval: `eval --out eval/runs/rerank.json`, `eval --no-rerank --out eval/runs/rerank-off.json`
   (must equal `source-order.json`), then two `eval --answers` runs.
4. Docs; commit; full check.

## Targets (step 3), compared with `eval/runs/source-order*.json`
- Rulebook MRR and at-rank-1 match the step-1 measurement for the chosen model (±0.01, since the
  same code path is used).
- Overall MRR ≥ 0.896 (today); hit_rate 1.00, recall 0.981, evidence 13/13 unchanged.
- Answers, two runs: `cites_expected` ≥ 0.97, `invalid_citations` 0, `not_covered` 1.00,
  `verdict_ok` ≥ 0.95, and no question that passed both `source-order-answers` runs fails both.
- `eval` wall time recorded (expect +30–60 s for 59 questions).

## Result (step 1, 2026-12-03): **not adopted**
Same simulation, N=10, against today's 0.882 / 22 at 1 / holdout 0.833 / off-topic 0.2. Latency is
the reranker call only, with 10 candidates on this 8-core CPU (simulation average; a warm re-run
over 12 questions gave a median of 4,674 ms for base and 5,846 ms for m3-int8).

| model, input | MRR | at 1 | holdout | drops (rank change) | ms/q | gate |
|---|---|---|---|---|---|---|
| bge-reranker-v2-m3-int8, text | 0.905 | 23 | 0.917 | 4 (all −1) | ~5,000 | fails 1, 2, 4 |
| bge-reranker-v2-m3-int8, title+text | 0.917 | 24 | 1.000 | 3 (`normal-spell-in-chain` 1 → 3) | ~5,700 | fails 2, 4 |
| bge-reranker-base, text | 0.905 | 23 | 0.833 | 3 (`normal-spell-in-chain` 1 → 3) | ~4,200 | fails 1, 2, 4 |
| **bge-reranker-base, title+text** | **0.923** | **24** | 0.917 | 2 (both −1) | **~4,300** | **fails 4 only** |

- **bge-reranker-base on title+text clears every quality condition.** It fixes `first-turn-battle`,
  `respond-to-counter-trap` (5 → 1) and `holdout-quick-effect-opponent-turn`; `set-spell-same-turn`
  (2 → 3) and `normal-spell-in-chain` (1 → 2) drop one rank each; off-topic hits unchanged.
- It misses the latency bar by about 4×. Every variant does: these models are 0.5–1 GB and score
  10 passages of up to ~1,500 characters each on CPU.
- rrf+ce variants stay at 0.878–0.896; none beats plain reranking.
- Per the gate, nothing is implemented. Changing the latency bar is a decision for the user, not
  a tuning step inside this spec. Fewer candidates would only roughly halve the time (still
  ~2 s) and would need its own measurement.
- Next candidate: the rulebook sub-heading split (`set-spell-same-turn`, `chain-to-summon`).
  Measured afterwards; also not adopted (`docs/specs/rulebook-subheadings.md`).
