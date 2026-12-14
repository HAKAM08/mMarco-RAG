# Phase 5B — Controlled BiGRU sequence-length experiments

## Scope and Phase 5A evidence

This phase tests a longer token cap using the original V3 contrastive objective and the same BiGRU shape. Phase 5A's 500-update runs each gained 0.33 percentage points on the 300 historical queries, with a paired interval of −1.00 to +2.00 points. Both lost recall on the supplementary queries. Duplicate weighting showed no repeatable advantage. The Phase 5A audit reproduced the saved V3 loss, found no tested padding or normalization discrepancy, and found mean positive and negative cosine similarities separated by about 0.137.

All three matched seed pairs completed their frozen 100-update budgets. The 256 cap reduced truncation and cost more CPU training time. Its historical Recall@5 gain was small, and unchanged-weight inference tied overall. No model was promoted.

Production keeps V3 Control, its 192-token embedding identity, BM25 L0, and experimental hybrid RRF. All experiments are CPU-only, under `checkpoints/v5b/`. No production source, existing checkpoint, tokenizer or historical result was changed. Only the pinned training and validation splits were used. The independent held-out file was never opened. [Phase 5A](PHASE_5A_EMBEDDING_OPTIMIZATION.md) · [Historical retrieval protocol](PHASE_1A_RETRIEVAL_BASELINE.md) · [Embedding provenance](PHASE_1B_STORAGE_RELIABILITY.md)

## Truncation and evidence-span review

Percentages below are truncated row occurrences. The candidate column counts unique passages fully retained out of 2,438. The machine report also records discarded-token fractions, absolute counts, and mean, standard deviation and p05/p50/p95 lengths by split and field. Every candidate remains in the ranking corpus at each cap.

| Cap | Train positive | Train negative | Validation positive | Validation negative | Fully retained corpus | Corpus tokens discarded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 27.41% | 21.53% | 25.25% | 24.65% | 1,839 / 2,438 | 9.43% |
| 192 | 5.32% | 3.34% | 4.90% | 4.20% | 2,325 / 2,438 | 1.41% |
| 256 | 0.69% | 0.38% | 0.60% | 0.45% | 2,423 / 2,438 | 0.20% |
| 384 | 0.006% | 0.025% | 0.00% | 0.00% | 2,438 / 2,438 | 0.00% |

No question exceeds 128 tokens. At 192, **851 training positives** and **98 validation positives** are truncated. At 256, these counts fall to **111** and **12**. For train positives, token discard falls from 1.584% to 0.204%. Corpus passage lengths have median 97 and p95 190. [Truncation measures](reports/phase5b/review-final/truncation.json)

Review preparation sampled up to six positive rows per split and cap stratum, with boundaries 193–224, 225–256, 257–384 and above 384. The **37 draft records** contain the original string, query, source row, token IDs and offsets for the first 192 tokens, the next 64, and the remainder. Token indexes are one-based. Character offsets are zero-based, half-open Python string offsets. Byte pieces can share character offsets. The proposed sentence spans use lexical overlap with non-stopword question terms. mMARCO labels a passage as relevant and does not adjudicate those spans. Reviewers should mark exact answer-bearing characters, whether a span crosses either cap, and whether evidence sufficient for the question occurs in the head, tail, both, or neither. [Draft span sheet](reports/phase5b/review-final/span-review.json)

The hard-negative sheet covers **24 annotated negatives** selected for high lexical overlap and **24 unjudged training-neighbor candidates** ranked by BM25. Query-known positives and explicit negatives are excluded from the unjudged candidates. Triage signals record topical similarity, near-gold text overlap and potential numerical mismatches. Eight candidates have a numerical mismatch signal, and none met the near-gold text threshold. The human review class and notes are blank. Use separate labels for topical-only, ambiguous, contradictory judgments, or likely false negatives. A number mismatch could reflect a different entity or context. Preserve original judgments and record any adjudication in the review sheet. [Draft negative sheet](reports/phase5b/review-final/negative-review.csv)

## Inference-only cap comparison

The first experiment used the exact same V3 Control weights, byte-level BPE, 300 historical queries, 2,438 candidate passages, gold labels and sorted exact cosine ranking. Query vectors matched byte for byte across caps in the historical run. Packed BiGRU recurrence accepts variable token widths. The cap is a tokenizer and input-batching policy which affects the forward and backward states and the masked mean. Separate embedding manifests use the cap as part of their identity. Both configurations re-encoded their passage corpus. The production manifest was left untouched.

| Cap | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Hit@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 | 15.00% | 25.33% | 29.00% | 36.67% | .2121 | .2488 | 29.00% |
| 256 | 15.00% | 25.00% | 29.00% | 36.33% | .2110 | .2473 | 29.00% |

At five, the cap change had one win on a short-positive query and one loss in the 193–256 band. The paired bootstrap interval is −1.00 to +1.00 percentage points overall.

| Gold-length membership | Queries | R@5 at 192 | R@5 at 256 |
| --- | ---: | ---: | ---: |
| Any gold within 192 | 289 | 28.37% | 28.72% |
| Any gold beyond 192 | 11 | 45.45% | 36.36% |
| Any gold from 193 to 256 | 10 | 40.00% | 30.00% |
| Any gold beyond 256 | 1 | 100.00% | 100.00% |

Membership is defined by any labeled passage in a band. Bands can overlap on multi-positive queries, and the over-192 group nests the two longer groups. The table uses all gold passages per query. The artifacts also report recall using only the relevant passages within each band. Sparse long groups limit inference. No tail spans were manually reviewed. [Inference-only results](reports/phase5b/inference.json)

Passage encoding including tokenization was 1,191 versus 1,044 passages/s at 192 and 256 in the initial two-thread run. Median/p95 latency across 60 individual query encodes was 1.48/2.06 ms versus 1.48/2.59 ms. The combined inference process peaked at 370.8 MiB of Windows working set. Its peak includes model loading, fixtures and ranking, so it is not cap-specific.

## Frozen training design and reproducibility

The machine-readable protocol was frozen before the inference benchmark and any new training scores. Eight-update pilots took 3.92 s and 5.10 s of training. The principal budget was **100 updates per arm and seed**. A 1,000-update epoch per arm across all six runs would take approximately 50 minutes before validation. Each matched pair starts with the same V3 weights and a fresh AdamW state, and consumes the same 1,600 distinct training rows from the full 16,000-row train pool. Known-positive labels come from all authorized training rows. Seeds are 44, 45 and 46. Training order alternates cap order in the middle seed.

Batch size 16, two Torch threads, LR 0.0001, temperature 0.1, weight decay 0.01, dropout 0.2, clip 1.0, original V3 multi-positive loss, no scheduler and masked mean pooling are common. A change in padded width can consume a different number of dropout draws and change later masks even with matched seeds. Validation occurs at initialization and the fixed endpoint. Supplementary scores are evaluated only after all endpoint checkpoints are frozen.

The reused trainer writes atomic `resume.pt`, a distinct trained-best file, and an immutable `endpoint.pt`. There is only one trained evaluation per run, so the train-selected best and fixed endpoint correspond to the same update. Optimizer, RNG state, progress, cap, pooling, software versions and input fingerprints are recorded. Interrupts preserve a resumable batch boundary. Periodic saves occur every 25 updates. Endpoint embedding identities use a deterministic hash of ordered weight tensors, cap, and the other model settings, with a research model-version namespace. The evaluation also records the SHA-256 of the checkpoint file itself.

## Training cost and fixed checkpoints

The CPU remained the Intel Core i7-4770HQ with four physical cores and eight logical threads. PyTorch 2.15.0+cpu reported no CUDA, with 5.26 GiB RAM available at audit and approximately 53.55 GiB free disk. Training time excludes preprocessing, validation, and checkpoint I/O. Peak Windows process memory also includes evaluation and token caches. Regression and audit jobs ran during portions of the sequence; these timings are approximate comparisons.

| Seed | Cap | Seconds | Examples/s | Peak MiB | Endpoint SHA-256 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 44 | 192 | 48.37 | 33.1 | 529.1 | `e05eb534caf0a2e365ed8e48c19b09231d33e47b22606a0fb826f5d59d84782b` |
| 44 | 256 | 56.39 | 28.4 | 540.2 | `b47fc0ee760ce14e9bbfdd1779e84ed09757ab3135cebf64a404fd3472bcbd9f` |
| 45 | 192 | 49.35 | 32.4 | 531.9 | `717c6d68171c6645ca17b19a9bdaa112b7106844bb5567d37b7795f9d313e804` |
| 45 | 256 | 57.40 | 27.9 | 536.9 | `056f87d345004de6fe997714e476fb6541fdc2ae84bca93889934593a41a3a22` |
| 46 | 192 | 49.58 | 32.3 | 533.4 | `f64791ae2a76c9758707f72ae76bca277d47b702f122d87f8e29e6bfa993cd13` |
| 46 | 256 | 53.37 | 30.0 | 543.9 | `b5ef14eb5a19cf74bc7b5f07046f66054e2993228f67b63fe3e7459f546cf665` |

Mean per-run training time was 49.10 s at 192 and 55.72 s at 256, or about 13.5% more at the longer cap. All six completed endpoints are stored at `checkpoints/v5b/seed<seed>-l<cap>/endpoint.pt`. The laboratory manifest for fixed-weight V3 at 192 was checked byte-for-byte as a record against the existing serving manifest.

## Retrieval at the six fixed endpoints

The scorer reloaded each checkpoint on CPU, checked its embedding identity and output normalization, and recomputed corpus embeddings. The [frozen evaluation](reports/phase5b/final.json) includes R@1/3/5/10, Hit@5, MRR@10 and nDCG@10 for both query groups, as well as per-query ranks and bootstrap comparisons. The 1,654 supplementary queries share the historical validation corpus and are development evidence.

| Configuration | Historical R@5 | Historical MRR@10 | Historical nDCG@10 | Supplementary R@5 | Supplementary MRR@10 | Supplementary nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 L0 | 86.67% | .7372 | .7734 | 83.31% | .7225 | .7609 |
| BM25 L1 | 87.00% | .7464 | .7848 | 86.46% | .7466 | .7853 |
| V3 Control L192 | 29.00% | .2121 | .2488 | 28.99% | .2152 | .2458 |
| V3 Control L256 | 29.00% | .2110 | .2473 | 28.69% | .2140 | .2444 |
| V3 Mined | 29.33% | .2058 | .2440 | 29.14% | .2169 | .2495 |
| V5-A | 29.33% | .2136 | .2493 | 28.42% | .2144 | .2452 |
| V5-B | 29.33% | .2141 | .2497 | 28.54% | .2151 | .2457 |
| Seed 44 L192 | 29.00% | .2097 | .2479 | 28.66% | .2127 | .2434 |
| Seed 44 L256 | 29.67% | .2105 | .2486 | 29.02% | .2127 | .2436 |
| Seed 45 L192 | 29.33% | .2082 | .2445 | 28.87% | .2170 | .2459 |
| Seed 45 L256 | 29.33% | .2023 | .2407 | 29.29% | .2160 | .2460 |
| Seed 46 L192 | 29.67% | .2123 | .2472 | 28.60% | .2127 | .2439 |
| Seed 46 L256 | 29.67% | .2091 | .2446 | 28.90% | .2139 | .2440 |

| Query set | L192 seed mean ± sample SD | L256 seed mean ± sample SD | Paired delta ± sample seed SD | 95% query-bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| Historical 300 | 29.33% ± 0.34 pp | 29.56% ± 0.20 pp | +0.22 ± 0.38 pp | −0.44 to +0.89 pp |
| Supplementary 1,654 | 28.71% ± 0.14 pp | 29.07% ± 0.20 pp | +0.36 ± 0.06 pp | −0.02 to +0.77 pp |

The query bootstrap resamples questions conditional on the three observed seeds. The sample seed SD instead describes variation among the three training outcomes. Neither estimates uncertainty from a larger population of independently trained models. At five, L256 had historical wins/losses of **3/1**, **1/1**, and **2/2** for seeds 44–46. Supplementary wins/losses were **17/11**, **16/9**, and **15/10**. Fixed V3 weights at 256 lost five net supplementary results at five versus V3 at 192. The warm-start difference therefore cannot be inferred from inference-only results.

The historical ranking rule selects **seed 46 L192** from the new endpoints, with 29.67% Recall@5 and .2123 MRR@10. Its supplementary Recall@5 is 28.60%, below serving V3's 28.99%. The L256 seed mean on supplementary is only 0.08 points above serving V3. These short continuation budgets and small differences provide no promotion case.

### Long-passage error analysis

| Group | Historical L256−L192 at five | Supplementary L256−L192 at five |
| --- | ---: | ---: |
| Any gold within 192 | +0.35 pp across 289 queries | +0.53 pp across 1,570 queries |
| Any gold beyond 192 | −3.03 pp across 11 queries | −2.75 pp across 85 queries |
| Any gold from 193 to 256 | −3.33 pp across 10 queries | −2.70 pp across 74 queries |
| Any gold beyond 256 | 0.00 pp across 1 query | −3.03 pp across 11 queries |

These are fixed-seed average changes using band-specific gold. The supplementary over-192 group had one query with an average gain and four with an average loss. Its query-bootstrap interval was −7.06 to +0.78 points. Across the short supplementary group, 33 queries improved on average and 12 worsened. Group counts can overlap. The small overall 256-cap gain comes from short-positive queries, while the long-positive subset moves in the opposite direction. Relevance labels give no information about where within those passages the evidence occurs.

### BM25 complementarity and synthetic document regression

For the historical 300, V3 L192 contributes **2/5/3/3** exclusive relevant query–passage pairs beyond BM25 L0 at depths **5/10/20/50**. Selected seed 46 L192 contributes **2/4/3/2**, and seed 44 L256 contributes **2/5/3/2**. V3's oracle union Recall is **87.33%/90.17%/92.67%/95.33%** compared with **87.33%/90.00%/92.67%/95.00%** for seed 46 L192. On supplementary, seed 44 L256 adds one exclusive gold pair at depths five and 20 versus V3 L192 and ties at ten and 50. The oracle uses known gold labels. The experiment did not measure an achieved hybrid gain.

On the unchanged Phase 4 synthetic and draft corpus, V3 L192 and fixed V3 L256 both reached **72.50% / 85.00%** evidence-group Recall@5/@10. L192 endpoints ranged from **72.50% to 76.25%** at five and all reached **85.00%** at ten. L256 endpoints ranged from **71.25% to 76.25%** at five and all reached **82.50%** at ten. Selected seed 46 L192 scored **76.25% / 85.00%**. The benchmark has 24 passages and 48 questions with synthetic or draft labels. There is no human-reviewed real-document result.

The final evaluation measured 1,203 versus 1,070 passages/s for fixed V3 L192/L256, including tokenization. Across the trained endpoints, the observed ranges were 989–1,232 passages/s at 192 and 928–1,010 at 256. Median single-query tokenization and encoding ranged from 1.54–1.95 ms at 192 and 1.52–2.06 ms at 256. The query lengths remain below both caps. The final multi-model evaluation peaked at about 724 MiB of process working set.

## Attention pooling and architecture costs

A research-only scalar scoring layer uses masked softmax over contextual states, then projects and normalizes the weighted mean. Its zero initialization yields uniform weights on valid tokens. Across the first 64 validation positives, the maximum absolute embedding deviation from masked mean was (8.94\times10^{-8}), padding attention was exactly zero, and the maximum entropy discrepancy from `log(length)` was (9.54\times10^{-7}). Invalid lengths reject, and the tests verify finite gradients and unit output norms. The scalar bias cancels under softmax. Attention training was deferred to retain the bounded three-pair design. The diagnostic establishes the intended pooling behavior and does not measure relevance. [Architecture and attention profile](reports/phase5b/architecture-profile.json)

| Change from baseline | Actual instantiated parameters | Resource implication |
| --- | ---: | --- |
| Baseline or sequence cap 256 | 578,432 | Same parameter memory and 512 bytes per FP32 embedding. Saturated 256-token sequences add up to one third more recurrent steps and intermediate states. Dynamic padding and the observed length distribution reduce the typical increase. |
| Scalar attention | 578,561 | Adds 129 parameters and one scalar projection plus masked softmax per token. No vector storage increase. |
| GRU hidden 128 per direction | 693,888 | Roughly three times the core recurrent matrix work per token. Contextual states double in width. |
| Token width 128 | 1,115,008 | Doubles the wordpiece table and increases recurrent core matrix work by roughly 1.5×. |
| Output 256 | 594,944 | Doubles vector storage to 1,024 bytes per FP32 embedding and doubles exhaustive dot-product length. |

Theoretical multipliers compare recurrent matrix sizes or stored vector widths, not measured CPU latency. AdamW also stores two optimizer moment tensors per trainable parameter. Widening remains secondary to labelled data quality and a fixed-width scaling comparison.

## Phase 5C data scaling proposal

The local metadata identifies `unicamp-dl/mmarco`, French Parquet train shards, seed 42 and buffered sampling. The recorded `refs/convert/parquet` is mutable. Remote availability, licenses, immutable provider revision and shard hashes must be verified during a separately authorized acquisition. No network acquisition or dataset change was performed in Phase 5B.

1. Compare nested 16k, 50k and 100k train collections, with 200k conditional on throughput and coverage. Add whole training components in a seeded order. Preserve the current tokenizer, 192 cap, original V3 loss and architecture. Measure both fixed-update and separately matched-epoch effects.
2. Stream immutable shards and audit French text, empty rows, duplicate triplets, reused negatives, subject distribution, tokenizer lengths and unjudged relevance. Build normalized exact query/passage components. Run shingled near-duplicate screening with reviewed thresholds before committing any split.
3. Keep present validation frozen. A custodian or authorized pre-existing exclusion index must verify that the new training candidates avoid all protected query and passage components, including near duplicates where practical. The existing split metadata has aggregate diagnostics rather than a usable membership index. Without an independently verified index or custodian check, make no old held-out separation claim. Use a newly isolated, provenance-disjoint evaluation protocol where required.
4. The existing 16k train JSONL is 14.66 MB. A linear extrapolation gives approximately 46, 92 and 183 MB of raw JSONL for 50k, 100k and 200k, before signatures, token caches or reports. At 30 training examples/s, one epoch takes approximately 28, 56 and 111 minutes. These estimates assume a similar length distribution and batching profile. Use chunked records, compact token IDs and bounded shuffle buffers. [Machine-readable data plan](reports/phase5b/dataset-scaling-plan.json)

## Tests and file inventory

Backend **141 passed**, with six optional MongoDB tests skipped. Frontend **18 passed**, and TypeScript, ESLint and the production build passed. New tests cover variable caps, dynamic padding, distinct cap identities, attention masks, uniform initialization, mean equivalence, finite gradients, normalized outputs, CPU checkpoint reload, resume cap guards, deterministic matched short-batch updates, split safeguards and review-offset boundaries. The full regression suite also includes Phase 5A's exact next-update resume test.

New files are `scripts/v5b_common.py`, `scripts/audit_embedding_v5b.py`, `scripts/train_embedding_v5b.py`, `scripts/evaluate_embedding_v5b.py`, `scripts/attention_embedding_v5b.py`, `scripts/profile_embedding_v5b.py`, `tests/test_embedding_v5b.py`, and the artifacts under `reports/phase5b/`. The existing research trainer `scripts/train_embedding_v5.py` gained an opt-in cap and Phase 5B checkpoint path. Git remains untracked on an unborn branch. No dependencies were installed.

## Exact reproduction and resume

Run from the repository root with the existing CPU PyTorch environment. Use fresh paths and run IDs.

```powershell
.venv\Scripts\python.exe -m scripts.audit_embedding_v5b --directory reports/phase5b/review-reproduction
.venv\Scripts\python.exe -m scripts.evaluate_embedding_v5b --stage inference --output reports/phase5b/inference-reproduction.json
foreach ($cap in 192,256) {
  .venv\Scripts\python.exe -m scripts.train_embedding_v5b --seed 44 --cap $cap --run-id "repro-pilot-l$cap" --pilot --inference-report reports/phase5b/inference-reproduction.json
  if ($LASTEXITCODE -ne 0) { throw 'Pilot failed' }
}
foreach ($seed in 44,45,46) {
  $caps = if ($seed -eq 45) { 256,192 } else { 192,256 }
  foreach ($cap in $caps) {
    .venv\Scripts\python.exe -m scripts.train_embedding_v5b --seed $seed --cap $cap --run-id "repro-seed$seed-l$cap" --inference-report reports/phase5b/inference-reproduction.json
    if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
  }
}
.venv\Scripts\python.exe -m scripts.evaluate_embedding_v5b --stage final --run-prefix repro- --output reports/phase5b/final-reproduction.json
.venv\Scripts\python.exe -m scripts.profile_embedding_v5b --output reports/phase5b/architecture-reproduction.json
```

Resume an interrupted, unfinished run with the same seed, cap, run ID and pilot flag.

```powershell
.venv\Scripts\python.exe -m scripts.train_embedding_v5b --seed 44 --cap 192 --run-id repro-seed44-l192 --inference-report reports/phase5b/inference-reproduction.json --resume
```

Run the existing regression suites with local storage:

```powershell
$env:AGENT_BACKEND = 'local'
$env:PFA_PHASE1C_MONGO = '0'
.venv\Scripts\python.exe -m pytest -q
Set-Location frontend
npm.cmd run test
npm.cmd run lint
npm.cmd run build
```
