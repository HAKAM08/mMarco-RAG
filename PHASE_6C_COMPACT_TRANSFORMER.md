# Phase 6C — Compact Transformer and full-exposure replication

Phase 6C completed all four new full D100 training runs. Across two seeds, Recall@5 averaged 34.27% for BiGRU, 36.18% for compact Transformer and 43.80% for the full Transformer. Compact improved on the near-parameter-matched BiGRU and had the highest training throughput, while the full Transformer remained the strongest retrieval and BM25-complementarity model. The compact model missed the frozen full-width quality and whole-corpus indexing milestones. Production continues to use V3 Control at 192 tokens and cached BM25 L0.

## Protocol

Phase 6B established seed-44 D100 fixed-endpoint Recall@5 of 34.05% for BiGRU and 44.25% for the full Transformer. The +10.20-point difference had a 95% paired query-bootstrap interval of +7.78 to +12.83 points. V3 Control scored 29.57%, BM25 L0 85.89%, and BM25 L1 86.82% on the same replacement-development corpus. [Phase 6B report](PHASE_6B_NEURAL_MODEL_TRAINING.md).

The Phase 6C plan reuses 100,000 D100 triplets, 6,250 updates, batch size 16, the V3 multi-positive loss, the frozen 8,000-entry BPE tokenizer, 192-token limit, AdamW at 0.001, weight decay 0.01, dropout 0.2, temperature 0.1, gradient clipping 1.0 and two CPU threads. Validation uses step zero and intervals of 250 updates. Initialization, order and dropout seeds are 44/4242/1044 and 45/4243/1045. All arms start from random weights. Each completed checkpoint must pass CPU reload and coverage verification against the deterministic order. [Frozen Phase 6C plan](reports/phase6c/protocol.json).

The compact milestones are an average Recall@5 shortfall of at most two points against the full Transformer, at least 1.5× its passage indexing throughput, and at most 0.02 absolute loss on each of MRR@10 and nDCG@10. Compact should exceed BiGRU's Recall@5 and stay within 5% of its parameter count. These are engineering milestones. A query-bootstrap lower bound above −2 points would support a conditional non-inferiority interpretation for the measured seeds and development corpus. The original held-out set is outside this protocol.

Python 3.11.9 and PyTorch 2.15.0+cpu ran on four physical and eight logical cores, with CUDA unavailable. The system had 9.44 GB of available RAM and 65.34 GB of free disk at the hardware check. The serving checkpoint SHA-256 was `4392d79c9f93997313bc5c3a7f17a6492f5be41dfc106f2981a18caf8372182a`, matching Phase 6B. Git had no resolvable HEAD.

## Replication measurements

Seed-45 BiGRU completed 6,250 updates and consumed 100,000 distinct rows. The evaluator regenerated the ordered sampler fingerprint `cff1d3605393ed5016bb669e3b0418ccd949ffdc494a8fb45d4133d1277d79cd` and verified the CPU-loaded endpoint bitmap. Its step-1,000 interim weights and bitmap exactly matched the separate Phase 6B seed-45 endpoint. The fixed endpoint achieved 34.48% Recall@5, 0.2713 MRR@10 and 0.3036 nDCG@10. Optimizer updates took 2,843.04 seconds, through final validation took 3,089.89 seconds and the peak working set was 611 MiB. Endpoint SHA-256 is `b449aa13ef496020f9f6ffbbf8de5bc68cef44771735cbd2f70f90c31dc187ea`. [BiGRU training ledger](reports/phase6/full-bigru-d100-s45-6250-budget_completed.json).

Seed-45 full Transformer completed the same 6,250 updates and 100,000 distinct rows with the same sampler fingerprint. Its step-1,000 weights and exposure bitmap also matched the earlier seed-45 endpoint exactly. It reached 43.34% Recall@5, 0.3389 MRR@10 and 0.3760 nDCG@10. Optimizer updates took 3,590.36 seconds, through final validation took 4,213.22 seconds and the peak working set was 794 MiB. Endpoint SHA-256 is `069ec5149b1e23399aaa89ba506a76a53a3fd47ba9804abe42680922fb166926`. [Transformer training ledger](reports/phase6/full-transformer-d100-s45-6250-budget_completed.json).

The full Transformer's seed-45 lead was +8.86 points of Recall@5, with 336 wins, 185 losses and 1,196 ties. The paired query interval was +6.18 to +11.44 points. Mean Recall@5 across both seeds was 34.27% for BiGRU and 43.80% for full Transformer, with seed sample SDs of 0.30 and 0.64 points. Mean paired improvement was +9.53 points, with a fixed-seed paired query interval of +7.64 to +11.51 points and paired seed sample SD of 0.95 points. [Seed-45 evaluation](reports/phase6c/replication-s45.json) · [Two-seed replication statistics](reports/phase6c/full-width-replication.json) · [Replication plot](reports/phase6c/plots/full-width-replication.png).

## Architecture

| Research architecture | Token width | Core | Head width | FFN width | Parameters |
| --- | ---: | --- | ---: | ---: | ---: |
| BiGRU | 64 | Bidirectional recurrence | — | — | 578,432 |
| Compact Transformer | 64 | Two bidirectional attention layers | 16 | 128 | 599,552 |
| Full Transformer | 128 | Two bidirectional attention layers | 32 | 256 | 1,330,048 |

The compact model uses four heads, learned position embeddings, GELU, residual connections and layer normalization. Both Transformers mask padded keys and use a masked token mean followed by a linear projection and L2 normalization. For a head, attention applies softmax to the valid-key scores from `QKᵀ / sqrt(d_head)` and uses those weights to sum the values. The compact model reduces the token, hidden, head and feed-forward widths together. It has 3.65% more trainable parameters than BiGRU. Comparable parameter counts leave differences in attention cost, recurrent computation and inductive bias. All three produce 128-dimensional vectors in distinct embedding spaces.

The 24-update compact overfit diagnostic reduced fixed training-batch loss from 2.4222 to 0.0167 and raised training-batch Recall@5 from 81.25% to 100%. A separate 16-update run consumed 256 distinct examples in 5.85 seconds of optimizer work, about 43.78 examples/s. Pilot metrics describe training mechanics. [Overfit ledger](reports/phase6/compact-overfit-24-budget_completed.json) · [Throughput ledger](reports/phase6/compact-throughput-16-budget_completed.json).

## Full D100 endpoints

All six compared endpoints have 6,250 updates and 100,000 distinct rows. Four runs were completed in Phase 6C, and Phase 6B supplied the two seed-44 controls. The two compact runs finished without interruption. Their fixed endpoints were also the scheduled best-development checkpoints.

| Model and seed | R@1 | R@3 | R@5 | R@10 | Hit@5 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiGRU 44 | 18.86% | 29.20% | 34.05% | 41.22% | 34.25% | .2567 | .2930 |
| BiGRU 45 | 21.03% | 29.38% | 34.48% | 41.17% | 34.71% | .2713 | .3036 |
| Compact 44 | 20.90% | 31.82% | 36.45% | 42.94% | 36.69% | .2793 | .3142 |
| Compact 45 | 20.94% | 30.95% | 35.90% | 43.19% | 36.05% | .2747 | .3116 |
| Full Transformer 44 | 26.99% | 38.63% | 44.25% | 51.96% | 44.50% | .3463 | .3868 |
| Full Transformer 45 | 26.65% | 38.20% | 43.34% | 49.59% | 43.51% | .3389 | .3760 |

| Training run | Update seconds | Seconds through final validation | Validation seconds | Examples/s | Peak working set | Cosine margin | Effective query rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiGRU 44 | 2,841.51 | 3,092.14 | 235.15 | 35.19 | 625.5 MiB | .1780 | 42.36 |
| BiGRU 45 | 2,843.04 | 3,089.89 | 230.94 | 35.17 | 610.9 MiB | .1733 | 41.70 |
| Compact 44 | 2,318.62 | 2,752.25 | 418.35 | 43.13 | 715.6 MiB | .1829 | 41.85 |
| Compact 45 | 2,335.88 | 2,774.85 | 422.88 | 42.81 | 715.3 MiB | .1864 | 40.29 |
| Full Transformer 44 | 3,584.57 | 4,218.61 | 614.54 | 27.90 | 796.9 MiB | .2071 | 42.00 |
| Full Transformer 45 | 3,590.36 | 4,213.22 | 604.48 | 27.85 | 793.5 MiB | .2041 | 41.25 |

The compact endpoint SHA-256 values are `4ca838f658eb0019d67ce4acd73c404b4346a35ec8263e3620c152323a33e3d3` at seed 44 and `de76852e26e50f6f64d56637442dbc55c5bc1da2bd20405666eca4989c9929f0` at seed 45. The separate best-development Recall@5 for BiGRU seed 44 was 34.88% and for full Transformer seed 45 was 43.53%. The other best-development files use their respective endpoint weights. Endpoint comparisons remain the primary analysis.

The CPU checkpoint inventories verify all four checkpoint types and the full ordered exposure schedules. Seed 44 used ordered SHA-256 `7328feff49e36d887efcb0db8db929840426c972068f83001ddc05c8e54da5ac`. Seed 45 used the sampler fingerprint recorded above. The evaluator matched all exposure bitmaps to the regenerated schedules. Ordered equivalence follows from deterministic sampler replay and saved row coverage. [Seed 44 evaluation](reports/phase6c/full-s44.json) · [Seed 45 evaluation](reports/phase6c/full-s45.json).

## Uncertainty and milestones

Two-seed Recall@5 sample SDs are 0.30 points for BiGRU, 0.39 for compact and 0.64 for full Transformer. Compact minus BiGRU was +2.40 points at seed 44 and +1.42 at seed 45. The fixed-seed mean was **+1.91 points**, with a paired 95% query-bootstrap interval of **+0.27 to +3.48 points** and paired seed sample SD of 0.69 points. Seed-45 query uncertainty still spans zero. Compact minus full was **−7.62 points**, paired query interval **−9.41 to −5.87 points**, paired seed sample SD 0.25 points. The interval is below the predeclared −2-point cutoff. Compact also trails full Transformer by about 0.066 MRR@10 and 0.068 nDCG@10 across seeds, both above the tolerated 0.02 loss. Two training seeds leave substantial uncertainty outside the observed seed pair. The same evaluation JSONs retain historical and supplementary continuity metrics, all reference models and per-query ranks. [Cross-seed metrics](reports/phase6c/summary.json) · [Paired endpoint plot](reports/phase6c/plots/full-recall5.png).

## CPU and indexing trade-offs

| Architecture | Query median / p95, seed 44 | Query median / p95, seed 45 | Corpus passages/s, seeds 44 / 45 | FP32 weight bytes |
| --- | ---: | ---: | ---: | ---: |
| BiGRU | 1.53 / 2.12 ms | 1.53 / 2.10 ms | 1,146 / 1,176 | 2,313,728 |
| Compact | 1.23 / 2.40 ms | 1.22 / 1.32 ms | 425 / 439 | 2,398,208 |
| Full Transformer | 1.29 / 1.56 ms | 1.31 / 1.48 ms | 287 / 294 | 5,320,192 |

The whole-corpus compact/full throughput ratio was **1.49×**, slightly below 1.5×. Raw weights exclude serialization overhead. The seed-44 research checkpoint files including optimizer and metadata occupy 9.14, 9.43 and 18.19 MB respectively. Corpus timings include tokenization, and query timings use 60 queries. For 1,000 / 10,000 / 100,000 passages, mean corpus rates imply approximate embedding times of **0.86 / 8.6 / 86 seconds** for BiGRU, **2.31 / 23.1 / 231 seconds** for compact, and **3.44 / 34.4 / 344 seconds** for full. These estimates exclude PDF extraction, storage, and vector index construction.

The controlled forward-only benchmark encoded the same tokenized passages across all models at batch sizes 1, 16, and 64. At batch 64, short/medium/long rates were 4,057/1,958/1,213 passages/s for BiGRU, 3,103/905/419 for compact, and 1,863/573/265 for full. Compact was 1.58–1.67× faster than full in those batch-64 buckets. Tokenizing all 2,923 corpus passages took 0.31 seconds in that isolated run. Mean seed-44 ledger forward/backward/optimizer times per update were 0.120/0.324/0.003 seconds for BiGRU, 0.293/0.072/0.004 for compact, and 0.419/0.146/0.007 for full. These are CPU observations under the configured thread count. [Length and batch-size measurements](reports/phase6c/indexing.json).

## BM25 and document evidence

| Seed and model | Exclusive gold beyond BM25 at 5 / 10 / 20 / 50 | Oracle union recall at the same depths | Synthetic evidence R@5 / R@10 |
| --- | --- | --- | --- |
| 44 BiGRU | 31 / 22 / 19 / 24 | 87.65% / 90.48% / 93.37% / 95.72% | 88.75% / 97.50% |
| 44 Compact | 35 / 26 / 18 / 26 | 87.92% / 90.75% / 93.31% / 95.84% | 92.50% / 96.25% |
| 44 Full | 53 / 49 / 34 / 36 | 88.97% / 92.09% / 94.24% / 96.42% | 80.00% / 95.00% |
| 45 BiGRU | 35 / 33 / 31 / 29 | 87.92% / 91.12% / 94.04% / 95.98% | 87.50% / 95.00% |
| 45 Compact | 35 / 30 / 24 / 27 | 87.92% / 90.98% / 93.66% / 95.89% | 85.00% / 92.50% |
| 45 Full | 44 / 38 / 27 / 28 | 88.45% / 91.45% / 93.84% / 95.95% | 83.75% / 98.75% |

The full Transformer contributed the most new gold at depth five for both seeds. BiGRU slightly exceeded it at depths 20 and 50 on seed 45, illustrating the sensitivity of complementarity to depth and seed. The evaluation artifacts include lexical-exclusive, shared-success and shared-failure counts. Oracle union uses known labels to score the merged candidate set. Synthetic evidence Recall@5 typically favors BiGRU or compact, and seed-45 synthetic Recall@10 favors the full model. The nine-case review packet carries model ranks, retrieved passages, expected evidence and blank human judgments. [Unadjudicated review packet](reports/phase6c/synthetic-review.json).

## Research decision

Across development Recall@5 and whole-corpus indexing throughput all three architectures lie on the observed Pareto frontier. Use the full Transformer as the Phase 7 teacher and primary semantic and shallow hybrid research candidate. Its seed-44 fixed endpoint is the best observed research checkpoint. BiGRU is the first student candidate for large collections and constrained memory, owing to its faster batched indexing and lowest working set. Compact is a second student and a candidate for smaller collections where quick training and short single-query latency matter. Its Recall@5 gain over BiGRU came with lower indexing throughput. Production promotion would require separate decisions on indexing cost, transfer to private document domains and embedding migration. The replacement corpus is repeatedly used development data, and exclusion of D100 from the original held-out corpus remains unverified.

The learning and throughput figures are under [seed 44 plots](reports/phase6c/plots/seed44) and [seed 45 plots](reports/phase6c/plots/seed45). Research changes are in `scripts/v6_common.py`, `scripts/evaluate_embedding_v6.py`, `scripts/summarize_embedding_v6b.py`, `scripts/plot_embedding_v6.py`, `scripts/benchmark_embedding_v6c.py`, `scripts/prepare_v6c_review.py` and `tests/test_transformer_v6.py`. Ledgers and checkpoints use the established `reports/phase6/` and `checkpoints/v6/` paths. New analysis artifacts use `reports/phase6c/`. No training run was interrupted.

## Reproduction and resume

From the repository root, run these commands in order and wait for each to finish. Use fresh run IDs to reproduce completed runs. For an interrupted run, repeat its original command with `--resume` appended and keep the same run ID, step budget and seeds.

```powershell
$python = '.venv\Scripts\python.exe'
& $python -u -m scripts.train_embedding_v6 --architecture bigru --run-id full-bigru-d100-s45 --stage full --pool D100 --steps 6250 --lr 0.001 --init-seed 45 --order-seed 4243 --dropout-seed 1045
& $python -u -m scripts.train_embedding_v6 --architecture transformer --run-id full-transformer-d100-s45 --stage full --pool D100 --steps 6250 --lr 0.001 --init-seed 45 --order-seed 4243 --dropout-seed 1045
& $python -u -m scripts.train_embedding_v6 --architecture transformer-compact --run-id compact-overfit --stage overfit --steps 24 --lr 0.001
& $python -u -m scripts.train_embedding_v6 --architecture transformer-compact --run-id compact-throughput --stage throughput --steps 16 --lr 0.001
& $python -u -m scripts.train_embedding_v6 --architecture transformer-compact --run-id full-transformer-compact-d100-s44 --stage full --pool D100 --steps 6250 --lr 0.001
& $python -u -m scripts.train_embedding_v6 --architecture transformer-compact --run-id full-transformer-compact-d100-s45 --stage full --pool D100 --steps 6250 --lr 0.001 --init-seed 45 --order-seed 4243 --dropout-seed 1045
& $python -m scripts.evaluate_embedding_v6 --runs full-bigru-d100 full-transformer-d100 --compact-run full-transformer-compact-d100-s44 --continuity --output reports/phase6c/full-s44.json
& $python -m scripts.evaluate_embedding_v6 --runs full-bigru-d100-s45 full-transformer-d100-s45 --compact-run full-transformer-compact-d100-s45 --continuity --output reports/phase6c/full-s45.json
& $python -m scripts.summarize_embedding_v6b --full --compact --evaluations reports/phase6c/full-s44.json reports/phase6c/full-s45.json --output reports/phase6c/summary.json --plot reports/phase6c/plots/full-recall5.png
& $python -m scripts.plot_embedding_v6 --bigru reports/phase6/full-bigru-d100-6250-budget_completed.json --transformer reports/phase6/full-transformer-d100-6250-budget_completed.json --compact reports/phase6/full-transformer-compact-d100-s44-6250-budget_completed.json --evaluation reports/phase6c/full-s44.json --output-dir reports/phase6c/plots/seed44
& $python -m scripts.plot_embedding_v6 --bigru reports/phase6/full-bigru-d100-s45-6250-budget_completed.json --transformer reports/phase6/full-transformer-d100-s45-6250-budget_completed.json --compact reports/phase6/full-transformer-compact-d100-s45-6250-budget_completed.json --evaluation reports/phase6c/full-s45.json --output-dir reports/phase6c/plots/seed45
& $python -m scripts.benchmark_embedding_v6c --output reports/phase6c/indexing.json
& $python -m scripts.prepare_v6c_review --evaluation reports/phase6c/full-s44.json --output reports/phase6c/synthetic-review.json
```

The exact command for resuming an interrupted compact seed-45 run is:

```powershell
.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture transformer-compact --run-id full-transformer-compact-d100-s45 --stage full --pool D100 --steps 6250 --lr 0.001 --init-seed 45 --order-seed 4243 --dropout-seed 1045 --resume
```

## Proposed Phase 7 design

Use the team's full Transformer checkpoint as the teacher candidate, subject to the full-exposure replication evidence. Compare a BiGRU student and, resources permitting, a compact Transformer student with equally trained non-distilled controls. The first experiment should match the starting weights, data orders, update budgets and candidate sets, changing only the loss by adding a teacher ranking-distribution KL term to the V3 contrastive objective. Then compare pairwise preference or similarity-score matching with predeclared budgets. A separate embedding-alignment arm would require controls for comparing distinct representation spaces. Cache teacher scores for deterministic candidate batches from authorized training data, with keys for checkpoint fingerprints, tokenizer, row order and candidate identities. Keep replacement-development questions out of the teacher target pipeline and leave the original held-out file untouched. No distillation was implemented in Phase 6C.

## Regression checks

Backend regression passed with 158 tests and six optional MongoDB skips. Frontend regression passed with 18 tests, TypeScript, ESLint and a production build. The compact configuration passed parameter count, CPU checkpoint round-trip and exact optimizer/RNG replay checks. Tests ran during part of the initial BiGRU replication, so its measured throughput includes some workstation contention.
