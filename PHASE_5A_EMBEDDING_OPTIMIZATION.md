# Phase 5A — Controlled BiGRU embedding optimization

## Scope and baseline

Phase 5A evaluates continued training of the team's custom BiGRU using the existing tokenizer and mMARCO-French data. The application remains on V3 Control and cached original BM25. No production code, data files, tokenizer files or historical checkpoints were edited. No live Atlas connection, extra model, extra dataset, or independent held-out data was used. Git still has an unborn HEAD and no tracked baseline.

The starting evidence is the [project audit](PROJECT_AUDIT.md), [reproduced retrieval benchmark](PHASE_1A_RETRIEVAL_BASELINE.md), [embedding provenance and storage report](PHASE_1B_STORAGE_RELIABILITY.md), [database report](PHASE_1C_DATABASE_INTEGRATION.md), [advanced retrieval report](PHASE_2_ADVANCED_RETRIEVAL.md), [authentication report](PHASE_2_5_AUTHENTICATION.md), [generation report](PHASE_3_RAG_GENERATION.md), and [Phase 4 document-domain study](PHASE_4_EXPLAINABLE_RAG.md).

## Historical training audit

| Stage | Architecture and training | Selection |
| --- | --- | --- |
| V1 | Custom word-level encoder. Each row supplies its positive and its annotated negative. Two cosine logits divided by 0.1 feed cross-entropy. Defaults are seed 42, AdamW at 0.001 and five epochs. | Validation pairwise accuracy, with loss breaking ties. |
| V2 | Custom byte-level BPE, packed BiGRU, 192-token cap. In-batch positive and explicit negative columns share a denominator. One diagonal target is credited. Same-query and repeated own-positive distractors are masked. Defaults are seed 42, AdamW at 0.0003 with weight decay 0.01, 16 rows per batch and four epochs. | Best validation contrastive loss, patience two. |
| V2 Extended | Warm start from V2, fresh AdamW at 0.0001, weight decay 0.01, seed 43, four additional epochs. Retains the V2 objective. | Validation loss; the saved initialization for V3 is cumulative epoch eight. |
| V3 Control | Warm start from `checkpoints/v2_extension/encoder_v2_extended_final.pt`, seed 44, fresh AdamW, LR 0.0001, weight decay 0.01, no scheduler, batch 16, temperature 0.1, dropout 0.2, gradient clip 1.0 and two planned epochs. Uses original annotated triplets and in-batch candidates. | Validation contrastive loss without mining, patience two and minimum decrease 0.0001. The active checkpoint records V3 epoch two. |
| V3 Mined | Same V3 initialization and budget. Adds unjudged train-mined columns at weight 0.25. | Same mining-free validation criterion. |
| V4 | Separate joint sequence-pair reranker warm-started from V3 Control. Pairwise softplus favors an annotated positive over the row negative. Defaults are seed 42, batch 16, two epochs, AdamW at 0.0002 with weight decay 0.01, clip 1.0. | Validation pairwise loss. The result is candidate-limited reranking. |

The V3 trainer verifies that the mined container preserves the original ordered triplets. The active Control metadata identifies the mined container for provenance and records zero added mined candidates. The metadata retains an inherited `seed=42`; `v3_seed=44` is the V3 run seed. The checkpoint contains the selected validation loss and pairwise accuracy. Full historical per-update loss, gradient, and embedding trajectories were unavailable. The architecture and validation loss were reproduced using the saved weights, which gave **1.9039451933** loss and **72.2%** pairwise accuracy.

The tokenizer uses NFC byte-level BPE with case preserved, no inserted special tokens, and the first 192 IDs. Empty sequences fall back to UNK. Dynamic right padding supplies lengths to a packed bidirectional GRU. A length mask excludes padding from the mean. The projection maps 128 pooled features to 128 dimensions, followed by L2 normalization. Query, positive and explicit negative encodings each run through shared weights. Training enables dropout on token embeddings and the pooled vector. Serving and validation disable dropout. The padding test changes suffix IDs and observes the same output as the unpadded sequence. The checkpoint has **578,432 parameters**.

## Authorized data audit

The original preparer builds connected groups by shared normalized exact questions or passages before seeded splitting. Phase 5A used only the pinned 16,000-row training file and 2,000-row validation file. The loader accepts only those two paths. The split audit found zero shared normalized exact questions or passages. The recorded grouping method establishes this exact-match boundary. It does not adjudicate near duplicates.

| Quantity | Training | Validation |
| --- | ---: | ---: |
| Rows | 16,000 | 2,000 |
| Unique exact questions | 15,470 | 1,954 |
| Unique exact positives | 15,556 | 1,962 |
| Unique exact negatives | 3,977 | 477 |
| Questions with multiple labeled positives | 114 | 10 |
| Truncated questions at 192 | 0 | 0 |
| Truncated positives | 851 (5.32%) | 98 (4.90%) |
| Truncated negatives | 535 (3.34%) | 84 (4.20%) |

Training has 530 repeated question rows, 444 repeated positive occurrences and 12,023 repeated negative occurrences beyond the first appearance. There were no empty fields, replacement characters, exact or normalized duplicate triplets, conflicting labels within a normalized query, or own-positive/negative collisions after prefix truncation. Ten passages appear in both roles across different training questions. Their roles depend on the question.

Training median BPE lengths for question, positive and negative were 11, 98 and 91. Their p95 lengths were 18, 194 and 184. Mean word-set Jaccard was 0.0899 for positive pairs versus 0.0644 for negative pairs. Positive overlap exceeded negative overlap in 70.61% of training triplets. The observed vocabulary comprised 7,827 token types, including 27 singletons and 110 types seen at most five times. Unknown-token counts were zero. [Data audit with distributions](reports/phase5a/data-quality-final.json)

## False-negative exposure and objective

The audit reconstructs the first historical DataLoader epoch by seeding Torch to 44 before constructing the original architecture and iterating the unmodified shuffle strategy. Across 1,000 batches, 16,000 anchors and 512,000 candidate pairs, there were zero off-diagonal labeled positives in positive columns, zero known-positive collisions in explicit-negative columns, and zero known positives left as negatives. This result covers the reconstructed first epoch only. Sparse labels leave possible unjudged false negatives. The 114 multi-positive query labels establish the opportunity for masking, even though those rows did not collide in this shuffle.

There were 53 batches with repeated candidate text, 55 duplicate columns across 32,000 candidate appearances, and 848 anchors with repeated eligible negative text. This is a small but measurable multiplicity effect. Repeating an annotated negative across rows does not establish that it is a true negative for other anchors.

V3 assigns logit `s(i,j) = cosine(i,j) / T`. For anchor `i`, `P_i` contains known positives among positive columns. Its eligible set `A_i` contains all positive columns plus explicit-negative columns whose text is not a known positive for that anchor. The loss is:

```text
mean_i [ logsumexp(s(i,j), j in A_i) - logsumexp(s(i,j), j in P_i) ]
```

V5-A invokes the historical loss directly. V5-B applies the same masks and subtracts `log(count(i, passage(j)))` from each eligible logit in both terms. The count is per anchor among eligible columns sharing normalized passage text. A group therefore contributes the mean of its exponentiated logits, preserving stochastic dropout views without giving additional weight to repeated columns. It reduces to V3 when eligible texts are distinct. Known positives in explicit-negative columns remain masked, and difficult eligible negatives remain in the denominator. Hand-calculated tests cover shared positives, masked negatives, repeated text, finite gradients and equivalence on unique columns.

## Observed limitations and hypotheses

The active model's annotated validation cosine means were 0.3742 positive and 0.2371 negative, a margin of 0.1371. Standard deviations were 0.2134 and 0.2153. Separation is limited. Mean cross-query cosine was 0.0207, mean query-dimension variance was 0.00763, and median projection norm before normalization was 0.5548. Together with the spread of pairwise cosines, these do not indicate global representation collapse on the sampled validation questions. They leave local geometry and effective-rank questions open.

The exact historical validation loss, unit norm and padding results provide no detected train/serve masking or padding discrepancy. Prefix truncation affects a measurable positive tail, though the audit does not locate answer spans. The available labels leave semantic false negatives unresolved. Historical records are insufficient to diagnose a training-era gradient instability or establish underfitting versus overfitting.

## Frozen experiment design

The [plan](reports/phase5a/experiment_plan.json) fixed the configuration and metrics before scoring either arm. Both warm-started from active V3 weights and reset AdamW. Both use seed 44, two CPU threads, batch size 16, LR 0.0001, temperature 0.1, weight decay 0.01, gradient cap 1.0, dropout 0.2, no scheduler and identical example order. This is continuation from team-trained weights. Token IDs are cached in memory. Every evaluation re-encodes with current weights. The trainer has epoch/step limits, early stopping by retrieval, atomic best/resume files and periodic checkpoints every 100 updates. A cooperative interrupt saves at a batch boundary. An abrupt failure can lose updates since the last periodic save.

The matched V5 shuffle is seeded explicitly per epoch and reproducible from step and seed. The historical first-epoch collision audit separately uses the original DataLoader shuffle. Both V5 pilots ran 24 updates from the same initialization. A took 11.23 s and B 16.86 s of training. The predeclared compute gate led to [500 matched updates](reports/phase5a/execution_budget.json) per arm, using the same 8,000 examples sampled without replacement from the 16,000-row split and the complete training positive-label map. Both runs restart from V3. A full epoch is 1,000 updates. The comparison intentionally holds the optimizer and batch denominator size fixed. Gradient accumulation would combine gradients from separate denominators unless embeddings shared a single contrastive calculation.

The 300 historical queries use seed 42 and the same 2,438 validation passages. Results use Recall@5, then MRR@10 and nDCG@10 for ordering. Both fixed endpoints are frozen before supplementary scoring. Supplementary queries share the validation corpus and are development evidence. C and D were deferred to avoid re-running V3 mining or changing an additional variable without evidence. Fresh random initialization was deferred in favor of matched continuation and its active checkpoint control.

## Completed training and diagnostics

Both arms completed their 500-update budget. They did not complete a full epoch. The 24-update pilots reached the same 29.33% Recall@5 as the fixed endpoints, compared with 29.00% at initialization. The [learning snapshots](reports/phase5a/learning-snapshots.png) show the three evaluation points, and the [cosine histograms](reports/phase5a/validation-cosines.png) show the positive and negative distributions. The short pilot and fixed-budget run restarted from the same weights and sampled the same early batches.

| Measurement | V3 Control | V5-A | V5-B |
| --- | ---: | ---: | ---: |
| Historical validation objective | 1.903945 | 1.902801 | 1.902918 |
| Mean train loss over consumed examples | — | 2.04514 | 2.04393 |
| Mean pre-clip gradient norm | — | 6.489 | 6.488 |
| Validation mean positive cosine | 0.37421 | 0.37760 | 0.37758 |
| Validation mean negative cosine | 0.23711 | 0.23960 | 0.23959 |
| Validation cosine margin | 0.13710 | 0.13800 | 0.13798 |
| Median pre-normalization norm | 0.55481 | 0.56005 | 0.55981 |
| Mean query pairwise cosine | 0.02072 | 0.01821 | 0.01814 |
| Masked negative pairs in consumed batches | — | 0.00% | 0.00% |
| Training time excluding validation and checkpoint I/O | — | 265.83 s | 251.89 s |
| Training examples/s | — | 30.09 | 31.76 |
| Windows process peak working set | — | 531.4 MiB | 536.8 MiB |

The machine was an Intel Core i7-4770HQ, four physical cores and eight logical threads, with PyTorch 2.15.0+cpu and no available CUDA. It had 15.88 GiB RAM, 5.52 GiB available, and 53.53 GiB disk free at audit. Peak working set includes Python, Torch, cached inputs, diagnostics and model state. Running regressions during part of A adds timing contention. The durations do not establish that the B loss runs faster. Gradient norms are measured before clipping, and the loss scales of A and B differ by construction. [A training artifact](reports/phase5a/matched-a-500-budget_completed.json) · [B training artifact](reports/phase5a/matched-b-500-budget_completed.json)

| Research checkpoint | SHA-256 |
| --- | --- |
| `checkpoints/v5/matched-a/best.pt` | `387b99120ddd28a57d64a4902d3e1644c4591b9bf55bfb0a060565f622597109` |
| `checkpoints/v5/matched-b/best.pt` | `42e090ec86f777096b930dd088ec0c224b00d18443c914900ef7a40b7ee1b856` |
| Active initialization `checkpoints/v3/control_best.pt` | `4392d79c9f93997313bc5c3a7f17a6492f5be41dfc106f2981a18caf8372182a` |

## Frozen retrieval results

| Historical 300-query method | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Hit@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 L0 | 64.00% | 82.50% | 86.67% | 88.67% | .7372 | .7734 | 87.00% |
| BM25 L1 | 65.00% | 81.83% | 87.00% | 90.67% | .7464 | .7848 | 87.33% |
| V3 Control | 15.00% | 25.33% | 29.00% | 36.67% | .2121 | .2488 | 29.00% |
| V3 Mined | 13.67% | 25.00% | 29.33% | 36.67% | .2058 | .2440 | 29.33% |
| V5-A | 15.00% | 25.67% | 29.33% | 36.33% | .2136 | .2493 | 29.33% |
| V5-B | 15.00% | 25.67% | 29.33% | 36.33% | .2141 | .2497 | 29.33% |

| Supplementary 1,654-query method | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Hit@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 L0 | 63.75% | 78.42% | 83.31% | 88.18% | .7225 | .7609 | 83.37% |
| BM25 L1 | 65.81% | 81.44% | 86.46% | 90.60% | .7466 | .7853 | 86.52% |
| V3 Control | 15.96% | 24.24% | 28.99% | 34.46% | .2152 | .2458 | 29.08% |
| V3 Mined | 16.17% | 24.40% | 29.14% | 35.52% | .2169 | .2495 | 29.20% |
| V5-A | 15.90% | 24.12% | 28.42% | 34.52% | .2144 | .2452 | 28.48% |
| V5-B | 16.02% | 24.06% | 28.54% | 34.52% | .2151 | .2457 | 28.60% |

**Interpretation.** V5-B is the highest-ranked V5 endpoint by the prespecified tie-break. It has no top-five recall advantage over A on any of the 300 selection queries. Against V3 Control, each arm recovered three top-five misses and lost two hits, for a net +0.33 percentage points and a paired 95% query-bootstrap interval of −1.00 to +2.00 points. The recovery examples concern microwaving sweet corn, hourly surgical nurse pay and normal glucose in cats. Lost examples concern the location of the world bodypainting festival and trazodone for insomnia. These swaps do not establish a systematic gain on one question type.

On the supplementary queries, A lost 26 hits and recovered 16; B lost 26 and recovered 18. B was −0.45 points relative to Control, paired interval −1.27 to +0.27 points. B recovered two hits relative to A, for +0.12 points with interval 0.00 to +0.30. The bootstrap resamples queries and does not measure training-seed sensitivity or adjust for model selection. The continuation result does not justify replacing V3 Control or adopting duplicate weighting as the next default objective. [Frozen rankings, metrics and bootstrap](reports/phase5a/frozen-retrieval.json)

### BM25 complementarity

The table counts gold query–passage pairs found exclusively by each dense branch beyond BM25 L0 at a fixed common depth. All frozen candidates use the same corpus.

| Depth per branch | Historical Control | Historical A / B | Supplementary Control | Supplementary A / B |
| --- | ---: | ---: | ---: | ---: |
| 5 | 2 | 2 / 2 | 20 | 20 / 20 |
| 10 | 5 | 5 / 5 | 14 | 14 / 14 |
| 20 | 3 | 3 / 3 | 11 | 10 / 10 |
| 50 | 3 | 2 / 2 | 18 | 18 / 18 |

For the historical sample, BM25 plus V5-B union Recall was 87.33%, 90.17%, 92.67% and 95.00% at the four depths. V3 Control offered the same first three values and 95.33% at 50. These are candidate unions with access to judged relevance for scoring. An online reranker or fusion rule could achieve less. There is no measured incremental gain over the V3 union.

### Encoding cost and document-domain check

| Checkpoint | Query encode median / p95 | Batched passage inference/s | Checkpoint size |
| --- | ---: | ---: | ---: |
| V3 Control | 1.74 / 3.04 ms | 1,332 | 2.21 MiB |
| V3 Mined | 1.50 / 2.10 ms | 1,416 | 2.21 MiB |
| V5-A | 1.73 / 3.43 ms | 1,503 | 6.71 MiB |
| V5-B | 1.57 / 3.64 ms | 1,429 | 6.71 MiB |

Single-query timings use the serving encoder, 60 historical questions and two Torch threads. Passage throughput uses cached token IDs and batches of up to 64, excluding tokenization. Timing differences are single-process observations with the same 578,432-parameter model shape. Larger V5 files contain AdamW state and evaluation history.

The pinned Phase 4 benchmark contains 24 passages and 48 questions from the 38-question synthetic pilot and earlier synthetic fixtures. V3 Control scored **72.50% / 85.00%** evidence-group Recall@5 / @10. Both V5 arms scored **72.50% / 83.75%**. These are draft or synthetic labels. No reviewed real-document judgments were available for this comparison.

## Reproduction and checkpoint management

```powershell
.venv\Scripts\python.exe -m scripts.audit_embedding_v5 --output reports/phase5a/data-reproduction.json
.venv\Scripts\python.exe -m scripts.train_embedding_v5 --arm A --run-id repro-pilot-a --max-steps 24
.venv\Scripts\python.exe -m scripts.train_embedding_v5 --arm B --run-id repro-pilot-b --max-steps 24
.venv\Scripts\python.exe -m scripts.train_embedding_v5 --arm A --run-id repro-a --max-steps 500
.venv\Scripts\python.exe -m scripts.train_embedding_v5 --arm B --run-id repro-b --max-steps 500
.venv\Scripts\python.exe -m scripts.evaluate_embedding_v5 --runs repro-a repro-b --output reports/phase5a/retrieval-reproduction.json
```

For an interrupted A run, resume with the same run ID and settings. The terminal budget is an absolute update count and can be extended up to the configured epoch limit. An extension is a new experimental budget and should be decided before examining its scores.

```powershell
.venv\Scripts\python.exe -m scripts.train_embedding_v5 --arm A --run-id repro-a --max-steps 500 --resume
```

New research checkpoints live under `checkpoints/v5/<run-id>`. The resume file carries live weights, optimizer state, RNG state, progress, configuration, validation history, input fingerprints and software versions. The best file stores the same fields at its selected trained point. Both are CPU-loadable. `AGENT_EMBEDDING_CHECKPOINT` was not changed.

## Tests and files

Backend **136 passed**, with six optional real MongoDB tests skipped. Frontend **18 passed**. TypeScript checking during the production build, ESLint and the build passed. New tests cover multi-positive masks, duplicate column weighting, stable finite gradients, deterministic batch order, split guards, padding and unit-norm embeddings, retrieval scoring, and exact next-update equivalence after restoring a saved optimizer and RNG state.

New code comprises `scripts/v5_common.py`, `scripts/audit_embedding_v5.py`, `scripts/train_embedding_v5.py`, `scripts/evaluate_embedding_v5.py`, `scripts/plot_embedding_v5.py`, and `tests/test_embedding_v5.py`. Plans, audits, metrics and plots are under `reports/phase5a/`. No additional package was installed.

## Phase 5B candidates

| Single-variable change | Approximate parameters | Cost and rationale |
| --- | ---: | --- |
| Max length 192 → 256 | 578,432 | No parameter growth. Up to 1.33× recurrent work for already capped sequences. Test first on reviewed tail passages with evidence beyond token 192, plus the unchanged all-query control. |
| Masked mean → learned scalar attention | 578,561 | Adds 129 parameters and a per-token score. Candidate if reviewed examples show relevant spans diluted by mean pooling. Compare once against masked mean. |
| Output 128 → 256 | 594,944 | Doubles vector bytes and dot-product work. Defer until evidence suggests projection capacity is limiting. |
| Hidden 64 → 128 per direction | 693,888 | Approximately triple recurrent core matrix operations per token. Defer until a controlled capacity comparison is justified. |
| Token width 64 → 128 | 1,115,008 | Approximately 1.5× recurrent core matrix work and doubles the embedding table. Defer pending better control evidence. |

Prioritize adjudicating difficult negatives and the truncation tail, followed by a matched multi-seed experiment. Freeze validation roles and retain V3 and BM25 baselines. New data acquisition, architecture changes, pretrained teachers, Transformers and distillation remain outside Phase 5A.
