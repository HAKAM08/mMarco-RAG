# Phase 5C — French mMARCO scaling under a separate development boundary

## Scope

The bounded acquisition, nested datasets and six matched fixed-update runs completed under the replacement-development protocol. Increasing the sampling pool from D16 to D100 changed Recall@5 by **+0.09 percentage points** on replacement development. This is below the predeclared two-point milestone. Full-exposure training remains pending. The original held-out exclusion remains unverified for expansion checkpoints.

This study compares nested training pools for the existing 578,432-parameter BiGRU, the custom 8,000-token BPE tokenizer, masked mean pooling, a 192-token cap, normalized 128D output and the original V3 multi-positive objective. It follows the [historical retrieval protocol](PHASE_1A_RETRIEVAL_BASELINE.md), [embedding provenance rules](PHASE_1B_STORAGE_RELIABILITY.md), [BM25 and RRF evaluation](PHASE_2_ADVANCED_RETRIEVAL.md), [Phase 4 synthetic study](PHASE_4_EXPLAINABLE_RAG.md), and the [Phase 5A](PHASE_5A_EMBEDDING_OPTIMIZATION.md) and [Phase 5B](PHASE_5B_ARCHITECTURE_OPTIMIZATION.md) control results. Production uses V3 Control and BM25 L0. The original held-out file was never opened, read, hashed, copied, or evaluated during this phase.

## Source provenance and rights

The original acquisition script records repository `unicamp-dl/mmarco`, French translated training triplets, `refs/convert/parquet`, seed 42 and ten shuffled French training shards. It used a 5,000-row streaming shuffle buffer by default, collapsed whitespace, normalized NFC, and skipped invalid rows and casefolded duplicates. It saved the three text fields alone. The split preparer joined rows by normalized question or by passage across positive and negative roles. It allocated whole components with a seeded approximate 80/10/10 split and verified exact cross-split overlap. The saved aggregate metadata records 20,000 rows, 4,395 components and a maximum component size of 204. It contains neither protected membership nor per-row upstream coordinates. The original mutable revision was never pinned, and the original row coordinates cannot be recovered from the available records. Different shards would not establish content separation.

The public Hugging Face metadata resolves the dataset card to `6d039c4638c0ba3e46a9cb7b498b145e7edc6230` and the converted Parquet branch to `d2da87d4433168219522a69ef38c30de16bbce80`. The phase acquired only `french/partial/train/0007.parquet` at that immutable revision. Its 193,969,147 bytes matched the public LFS SHA-256 `eb0f32edf714fe0136bb719680e2b1c730839ae6945da995fb26e24ad8c0ef13`. This pins the new source, not the historical acquisition.

The mMARCO card lists Apache 2.0. Microsoft's underlying MS MARCO page specifies non-commercial research terms and cautions about rights in the source material. This run uses the data for non-commercial research. Review both upstream notices before redistributing corpora or using results in a different setting. [mMARCO card](https://huggingface.co/datasets/unicamp-dl/mmarco) · [MS MARCO terms](https://microsoft.github.io/msmarco/Datasets.html#terms-and-conditions)

## Bounded acquisition

The data volume had approximately 53.37 GiB free and the process environment approximately 5.21 GiB RAM available at audit. PyArrow and HTTPX were already installed. The [acquisition plan](reports/phase5c/source-plan.json) allowed one French shard, at most 205 MB transfer and a 1 GB acquisition workspace. The fetcher enforces pinned byte size, verifies SHA-256, resumes only when the CDN honors the exact requested range, and publishes the shard only after verification.

The shard had 562,000 rows. A seeded uniform sample chose 125,000 physical row positions without replacement. Parquet batches were read incrementally, and valid rows were written in source order with repository, revision, shard and zero-based row ordinal. One sampled record failed validation. Acquisition yielded **124,999 quarantined rows**. The transfer and checksum stage took **33.24 s**. Transfer plus parse and export took **44.81 s**. The downloaded bytes plus JSONL occupied about **315.5 MiB** before prepared copies. Resume preserves downloaded bytes and reruns an unfinished sample export deterministically.

## Split protection and nested pools

The original held-out exclusion cannot be established from available metadata. Expanded runs are **expansion-development only** and are ineligible for evaluation on the original held-out set pending separate custodian verification. The replacement-development protocol uses whole components chosen from the new sample. It excludes exact connections to V3's known D16 training inputs and to historical validation, including positive-to-negative passage matches. A separately frozen development file is then protected against every training pool.

Exact grouping uses NFC, collapsed whitespace and casefolded text, with a shared namespace for both passage roles. It builds a union-find over the union of D16, historical validation and acquired candidates. Consequently, an acquired candidate that links multiple records cannot hide a protected connection by appearing in a different input partition. D16 stays an exact immutable prefix. Eligible added components are traversed in a seeded order and added whole where they fit.

Near screening uses character four-shingle sets for normalized queries and word three-shingle sets for passages. A 64-bit BLAKE2b shingle hash, globally ordered prefix postings and a length bound nominate candidates. Set Jaccard ≥ 0.82 is then verified. This avoids exhaustive pair comparisons. Short texts use reduced shingle width. Components linked by candidate text resembling frozen development or historical validation are excluded as a unit. Hash collision risk is small, while wording variants with low shingle overlap can evade detection and boilerplate can cause conservative exclusions. The threshold is an operational rule without a semantic adjudication claim.

| Collection | Rows | Unique questions | Unique positives | Unique negatives | Added relative to D16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D16 | 16,000 | 15,470 | 15,556 | 3,977 | 0 |
| D50 | 50,000 | 43,775 | 44,180 | 23,621 | 34,000 |
| D100 | 100,000 | 85,357 | 86,147 | 52,534 | 84,000 |
| Replacement development | 2,000 | 1,717 | 1,729 | 1,209 | — |

Acquired exclusions were 431 normalized duplicate triplets, 24,010 rows attached to historical validation exact components, 360 rows in additional protected near-match components, and 2,000 rows reserved for development. The largest exact component had 23,868 rows. A further 14,198 eligible rows were unallocated after reaching the cap. Pool preparation took 247.86 s. The manifests record dataset SHA-256, source revision and shard distribution, tokenizer identity, component histogram, exclusions and actual sizes.

The recheck found zero exact query and passage overlaps and zero near-matching rows between replacement development and all three pools. It found zero exact historical validation overlaps and zero near matches from added rows. The inherited D16 prefix had 15 near matches to historical validation under the current shingle rule. The old validation figures are therefore continuity diagnostics, with the original split's exact-match protection and a known near-duplicate limitation. [Boundary recheck](reports/phase5c/boundary-verification.json) · [Dataset manifest](reports/phase5c/datasets.json)

Phase 5B's evidence-span and negative-review packets remain drafts. The language audit uses a French-function-word indicator and lexical overlap. It is not a language classifier or a review of translation fidelity. Explicit triple negatives retain their source role, and other in-batch candidates remain unjudged.

D100 used 7,863 observed BPE types, compared with 7,827 for D16, and had zero unknown tokens in the full token audit. The fraction of positives truncated at 192 grew from 5.32% to 5.94%. The fraction of queries with a common French function word was 92.6% in D100 and 92.4% in D16. Two normalized queries in D50 and D100 show positive/negative label conflicts across rows. Original labels are preserved, and the historical multi-positive loss masks known positives from the explicit-negative columns. [Quality and length distributions](reports/phase5c/quality.json)

## Scalable training and protocol

The research loader streams JSONL in batches of 512 to little-endian uint16 token IDs, uint64 offsets and fixed-width normalized text digests. NumPy memory mapping supplies selected rows, and each batch is padded locally. A full-pool positive map connects the digest of a normalized query to every labeled positive digest. The existing V3 loss consumes the same positive and negative relationships with negligible digest collision risk. Cache manifests protect every file plus the dataset and tokenizer fingerprints. Deterministic shuffle permutations are seeded per epoch.

The trainer gates intake on an independently rechecked development boundary, dataset fingerprints and nested prefixes. It keeps a bitmap of consumed rows, counts D16 versus new exposures, and writes an atomic resumable checkpoint every 25 updates. Resume restores the optimizer, Torch and Python RNG state, progress and exposure bitmap. It rejects mismatched datasets, configuration or plan. Selection uses the sole trained endpoint in each fixed-budget run. CPU-loadable endpoint and trained-best files have separate names. Production embedding settings are not used to select or activate research checkpoints.

The [frozen plan](reports/phase5c/training-plan.json) uses V3 Control initialization, fresh AdamW at `1e-4`, batch 16, temperature 0.1, weight decay 0.01, dropout 0.2, clip 1.0, two CPU threads, and seeds 44 and 45. It predeclares an eight-update pilot and 100 matched updates per pool and seed, with a practical milestone of +2 Recall@5 points on replacement development, supportive ranks and replication. This is a continuation experiment from a D16-trained checkpoint. The primary estimand is the effect of changing the pool available under equal updates. It also changes the mix of revisited and new examples. An equal-epoch experiment would deliberately increase updates with pool size and cannot isolate pool size alone.

The D100 pilot consumed 128 unique examples, including 106 new rows. It spent 4.03 s in model updates and associated batch work, including 0.015 s in batch preparation. Initial D100 cache preparation took 27.55 s during overlapping audit activity. The pilot process peaked at approximately 507 MiB. Its measured rate of 31.74 examples/s projects one epoch at approximately 8.4 minutes for D16, 26.3 minutes for D50 and 52.5 minutes for D100 before evaluation, cache construction and checkpoint I/O. Full exposure and matched random-initialization runs are pending.

An independent data-size ablation from scratch should initialize BiGRU once per seed and match checkpoints across all three pools from those weights. Run fixed-update and full-exposure stages separately with the same architecture and tokenizer as the continued models. Compare within each initialization protocol first. The continuation study cannot estimate the effect of scaling on a model that has never seen D16.

## Fixed-compute training results

All six 100-update endpoints completed. Each consumed 1,600 unique examples, equal to 10%, 3.2% and 1.6% of D16, D50 and D100 respectively. D100 had the largest number of newly acquired triplets consumed. A new triplet can still share a question or passage with an existing triplet.

| Seed and pool | D16 / new rows | Update time | Peak RAM | Mean loss | Mean pre-clip gradient norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 44 D16 | 1,600 / 0 | 49.84 s | 468.5 MiB | 2.0189 | 6.420 |
| 44 D50 | 512 / 1,088 | 50.46 s | 492.0 MiB | 2.3124 | 6.803 |
| 44 D100 | 283 / 1,317 | 51.77 s | 489.3 MiB | 2.3994 | 6.941 |
| 45 D16 | 1,600 / 0 | 49.74 s | 430.1 MiB | 2.0870 | 6.570 |
| 45 D50 | 511 / 1,089 | 49.68 s | 448.2 MiB | 2.2696 | 6.765 |
| 45 D100 | 267 / 1,333 | 50.43 s | 471.5 MiB | 2.3687 | 6.926 |

Update time includes data preparation and model computation and excludes cache construction, validation and checkpoint writes. It corresponds to approximately 30.9–32.2 examples/s. Batch preparation totaled 0.135–0.151 s per run. Initial cache construction took 4.43 s on D16, 13.81 s on D50 and 27.55 s on the pilot's D100. Later runs reused the immutable cache. Known-positive explicit-negative masks had zero observed collisions in these sampled batches. Duplicate candidate-column counts were 5/2/0 for seed 44 and 4/1/0 for seed 45 across D16/D50/D100. The loss values compare draws from different data pools. They do not measure relative retrieval quality. The replacement-development positive-minus-negative cosine margins were 0.1472–0.1488. The historical V3 margin of roughly 0.137 uses a different evaluation corpus. [Learning curves](reports/phase5c/fixed-compute-curves.png) · [Cosine distributions](reports/phase5c/expansion-development-cosines.png)

| Endpoint directory under `checkpoints/v5c/` | SHA-256 of `endpoint.pt` |
| --- | --- |
| `seed44-D16` | `a161d56285e7993f8795e542e1a0a51b5745db799b4faf2741d2c0b48a3dfa6f` |
| `seed44-D50` | `b26bda35cf841e43888467803180500d0193498be763575fd108a64929713e4d` |
| `seed44-D100` | `e9f30e44187da6a574790c9ac5e73707715882b302bf2534a483ef65677a19c8` |
| `seed45-D16` | `e173b1571b651a1bfb0118bed5a551f0fedfef7a171e74fa686e913b11860684` |
| `seed45-D50` | `70a375ca30a48954112cd9a89ccf6997bb10154aec229211c9d8ad87e15163f1` |
| `seed45-D100` | `987ec12dab184bc28953e0687b009ee866ea79bf19435e6eb1963aa3bfcae14a` |

## Frozen retrieval evaluation

| Method | Replacement development R@5 | Replacement MRR@10 | Replacement nDCG@10 | Historical R@5 | Supplementary R@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 L0 | 85.89% | .7384 | .7756 | 86.67% | 83.31% |
| BM25 L1 | 86.82% | .7518 | .7893 | 87.00% | 86.46% |
| V3 Control | 29.57% | .2230 | .2531 | 29.00% | 28.99% |
| V3 Mined | 28.49% | .2202 | .2515 | 29.33% | 29.14% |
| V5-A | 29.68% | .2210 | .2516 | 29.33% | 28.42% |
| V5-B | 29.68% | .2210 | .2515 | 29.33% | 28.54% |
| Best V5B endpoint | 28.90% | .2204 | .2501 | 29.67% | 28.60% |
| Seed 44 D16 | 29.45% | .2228 | .2529 | 29.00% | 28.66% |
| Seed 44 D50 | 29.45% | .2228 | .2525 | 30.00% | 28.57% |
| Seed 44 D100 | 29.45% | .2227 | .2526 | 29.33% | 29.14% |
| Seed 45 D16 | 29.33% | .2240 | .2537 | 29.33% | 28.87% |
| Seed 45 D50 | 29.49% | .2204 | .2506 | 28.00% | 28.87% |
| Seed 45 D100 | 29.51% | .2231 | .2537 | 28.67% | 29.02% |

Replacement development used **1,717 distinct queries** and the full unique passage pool derived from its frozen triplets. The historical and supplementary 300/1,654 queries share the old 2,438-passage pool and are labeled continuity diagnostics. The [evaluation artifact](reports/phase5c/final-evaluation.json) contains Recall@1/3/5/10, Hit@5, MRR@10, nDCG@10, per-query ranks, timing, memory and model identities.

On replacement development, D50 versus matched D16 gained **+0.08 percentage points** on average, with a fixed-seed query-bootstrap interval of **−0.46 to +0.61 points**. D100 gained **+0.09 points**, interval **−0.41 to +0.55**. The seed-level sample SD of the paired differences was 0.11 and 0.12 points respectively. The fixed-seed query bootstrap captures sampling variation over evaluation questions and does not capture training-seed uncertainty. The seed 44 D100 result had 16 wins and 16 losses against matched D16. Seed 45 had 17 wins and 14 losses, including partial effects on multi-positive judgments.

The top Phase 5C endpoint by replacement Recall@5 was **`checkpoints/v5c/seed45-D100/endpoint.pt`**, at 29.51%, versus 29.57% for V3 Control. The two D100 endpoints modestly improved supplementary recall over their matched D16 controls, with smaller or mixed historical results. The direction and effect size do not establish a practically meaningful scaling gain at this exposure. The replacement baseline positive/negative cosine margin was **0.1485**. Endpoints at 0.1472–0.1488 did not show systematic separation improvement on the same development triplets.

### Error slices, complementarity and document regression

The numerical proxy slice contains 23 questions with digits. Both seeds move from 30.43% at D16 to 34.78% at D50 and D100, a one-question equivalent change. The 367-query low-lexical-overlap slice showed mixed changes. These are heuristic slices with no human labels for numerical reasoning or paraphrase ability. Long-passage, word overlap and per-query change records are exported where the slice has eligible questions. Entity resolution, ambiguity, exact terminology and cross-language competence remain unmeasured as labeled categories.

On replacement development, V3 Control contributed 18/15/12/17 exclusive gold query–passage pairs beyond BM25 L0 at depths 5/10/20/50. Seed 45 D100 contributed 17/13/13/17. Oracle union recall at those depths was 86.90%/90.07%/92.96%/95.31% for V3 Control and 86.84%/89.95%/93.02%/95.31% for seed 45 D100. This is candidate coverage under known labels. No hybrid ranking performance is inferred.

The unchanged Phase 4 synthetic fixture gave **72.50% / 85.00%** evidence-group Recall@5/@10 for V3 Control and **75.00% / 82.50%** for seed 45 D100. The benchmark checks page-aware evidence groups on 24 passages and 48 synthetic or draft questions. It has no new human-adjudicated labels.

The replacement evaluation measured V3 at 1.56 ms median and 2.37 ms p95 query encoding, and seed 45 D100 at 1.69 ms median and 3.34 ms p95. Passage encoding including tokenization was about 1,121 and 1,199 passages/s, respectively, in that run. Both retain 578,432 parameters. The multi-model evaluator peaked at approximately 1.03 GiB Windows working set. Differences from these sequential timing samples do not establish an architectural speed gain.
## Tests and files

The full backend regression returned **146 passed**, with six opt-in real MongoDB tests skipped. Frontend **18 passed**, and ESLint, TypeScript and the production build passed. Added tests cover pinned revision validation, bounded range-resume behavior, normalized duplicate and transitive protection, deterministic compact tokenization, nesting, dataset identity mismatch, CPU checkpoint reload and arbitrary path rejection. The existing suites cover exact next-update resume behavior, ranking and production behavior. Live MongoDB and Atlas were not used. Git remains untracked on its unborn branch.

New scripts are `scripts/acquire_mmarco_v5c.py`, `prepare_mmarco_v5c.py`, `verify_mmarco_v5c.py`, `audit_mmarco_v5c.py`, `train_embedding_v5c.py`, `evaluate_embedding_v5c.py` and `plot_embedding_v5c.py`. Tests are in `tests/test_embedding_v5c.py`. The new `.gitignore` entry excludes `data/research/`, where acquired bytes, pools and compact caches live. Reports and plans are under `reports/phase5c/` and checkpoints under `checkpoints/v5c/`.

## Reproduction

Run from the repository root. Network acquisition uses the recorded immutable pin. Use fresh run names for reproduction.

```powershell
.venv\Scripts\python.exe -m scripts.acquire_mmarco_v5c --run repro-quarantine
.venv\Scripts\python.exe -m scripts.prepare_mmarco_v5c --quarantine repro-quarantine --run repro-pools
.venv\Scripts\python.exe -m scripts.verify_mmarco_v5c --dataset repro-pools
.venv\Scripts\python.exe -m scripts.audit_mmarco_v5c --dataset repro-pools --output reports/phase5c/quality-reproduction.json
.venv\Scripts\python.exe -m scripts.train_embedding_v5c --dataset repro-pools --pool D100 --run-id repro-pilot-D100 --seed 44 --steps 8
foreach ($seed in 44,45) {
  $pools = if ($seed -eq 44) { 'D16','D50','D100' } else { 'D100','D50','D16' }
  foreach ($pool in $pools) {
    .venv\Scripts\python.exe -m scripts.train_embedding_v5c --dataset repro-pools --pool $pool --run-id "repro-seed$seed-$pool" --seed $seed --steps 100
    if ($LASTEXITCODE -ne 0) { throw 'Training did not complete' }
  }
}
.venv\Scripts\python.exe -m scripts.evaluate_embedding_v5c --dataset repro-pools --runs repro-seed44-D16 repro-seed44-D50 repro-seed44-D100 repro-seed45-D16 repro-seed45-D50 repro-seed45-D100 --output reports/phase5c/eval-reproduction.json
```

Resume an incomplete download or training run at the original budget:

```powershell
.venv\Scripts\python.exe -m scripts.acquire_mmarco_v5c --run repro-quarantine --resume
.venv\Scripts\python.exe -m scripts.train_embedding_v5c --dataset repro-pools --pool D100 --run-id repro-seed44-D100 --seed 44 --steps 100 --resume
```

One full exposure per pool is a separate experiment. Start it only within a separately scheduled compute window.

```powershell
.venv\Scripts\python.exe -m scripts.train_embedding_v5c --dataset frozen-pools --pool D16 --run-id epoch-D16-s44 --seed 44 --steps 1000
.venv\Scripts\python.exe -m scripts.train_embedding_v5c --dataset frozen-pools --pool D50 --run-id epoch-D50-s44 --seed 44 --steps 3125
.venv\Scripts\python.exe -m scripts.train_embedding_v5c --dataset frozen-pools --pool D100 --run-id epoch-D100-s44 --seed 44 --steps 6250
```

## Phase 6 proposal

First compare randomly initialized BiGRU and a custom Transformer under matched shuffled rows, updates, objective and tokenizer. This controls for the warm-start difference in Phase 5C. Use two encoder layers, width 128, four 32D attention heads, FFN width 256, a 192-token cap, length masks, masked mean pooling and a normalized 128D projection. FFN width 512 is a later single-variable ablation. With a learned 192×128 positional table and the usual projection biases and per-layer norms, the 256 and 512 FFN versions are approximately **1,330,048** and **1,461,632** parameters. Sinusoidal positions remove 24,576 trainable parameters. At length 192 the 256-wide two-layer core needs roughly 69 million multiply-accumulates per sequence versus about 9.4 million in the current BiGRU recurrent matrices. That ratio is theoretical. Run a short measured CPU pilot before fixing updates. Keep the expansion development boundary frozen and independently resolve the old held-out boundary before using it.
