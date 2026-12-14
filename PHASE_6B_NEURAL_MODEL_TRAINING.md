# Phase 6B — Neural model training

Phase 6B completed all six requested runs. Each matched arm consumed 16,000 distinct rows, and each full-exposure arm consumed all 100,000 D100 rows. The Transformer led BiGRU in both 1,000-update seed pairs and reached 44.25% versus 34.05% Recall@5 after full exposure. Mature V3 Control scored 29.57% and BM25 L0 scored 85.89%. The next research priority is to replicate full-exposure Transformer performance, retain BiGRU as the CPU indexing control, and isolate model capacity in a parameter-matched experiment. The application continues to serve V3 Control with a 192-token cap and cached BM25 L0 as the default.

## Experimental protocol

Phase 6B compares two randomly initialized encoders with shared weights for queries and passages within each model. The BiGRU has 578,432 trainable parameters and uses 64-dimensional token embeddings and 64 recurrent units per direction. The Transformer has 1,330,048 trainable parameters and uses two bidirectional encoder layers, width 128, four heads, width-256 GELU feed-forward blocks and learned position embeddings. Both use masked mean pooling and L2-normalized 128-dimensional projections. The comparison changes architectural family and parameter capacity together.

Both arms use the frozen D100 pool, the original 8,000-token Byte-level BPE tokenizer, a 192-token cap, the V3 multi-positive contrastive objective, AdamW at 0.001, weight decay 0.01, temperature 0.1, dropout 0.2, gradient clipping at 1.0, batch size 16 and two CPU threads. The first pair uses initialization, order and dropout seeds 44, 4242 and 1044. The replication uses 45, 4243 and 1045. The matched pairs train for 1,000 updates and the full-exposure pair for 6,250 updates from fresh random initialization. Validation runs at step zero and every 250 updates. The frozen configuration is in [the Phase 6 training plan](reports/phase6/training-plan.json).

## Preflight and evaluation boundary

Preflight found four physical and eight logical CPU cores, 17.05 GB total RAM, 9.87 GB available RAM and 66.16 GB available disk. The virtual environment uses Python 3.11.9 and PyTorch 2.15.0+cpu with CUDA unavailable. Git has no resolvable `HEAD`, so the production file check uses a direct fingerprint. [Machine-readable preflight](reports/phase6b/preflight.json).

| Input | SHA-256 |
| --- | --- |
| D100 | `8b744ad7bf5585cb495a5bcab09d7587b9bd913154a249e86dbc9685e7e2794d` |
| Replacement development | `7d646dc5857298a3cffe0b7883331a66deef522c5b5d5cf212f5d6c6db4e0b13` |
| Tokenizer | `613bbaef4682ee7a6c25e90953ee6dddb260694bc3a932b333625f2388ecc2bd` |
| Serving checkpoint | `4392d79c9f93997313bc5c3a7f17a6492f5be41dfc106f2981a18caf8372182a` |

The primary development corpus has 1,717 distinct queries and 2,923 candidates. The Phase 5C screening report records zero detected exact and near matches with the training pools under its documented rule. Repeated use for model selection makes the corpus development evidence. Historical and supplementary metrics serve as continuity diagnostics because the legacy split has inherited near matches. Exclusion from the original independent held-out set remains unverified for D100. The Phase 4 fixture measures synthetic evidence-group retrieval and includes draft annotations.

## First matched run measurements

| Run | Updates | Distinct rows | Update seconds | Seconds through final validation | Examples/s | Peak working set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `matched-bigru` | 1,000 | 16,000 | 468.04 | 519.08 | 34.19 | 591.39 MiB |
| `matched-transformer` | 1,000 | 16,000 | 576.04 | 696.59 | 27.78 | 751.20 MiB |

BiGRU consumed 2,526 rows from D16 and 13,474 additional D100 rows. Its development Recall@5 at steps 0, 250, 500, 750 and 1,000 was 11.46%, 12.08%, 14.61%, 15.94% and 17.69%. The scheduled endpoint evaluation measured Recall@1/3/10 of 9.01%/14.37%/22.35%, Hit@5 of 17.94%, MRR@10 of 0.1291 and nDCG@10 of 0.1503. Mean positive and explicit-negative cosine similarities were 0.4284 and 0.3185, and effective query rank was 41.33. The final batch loss was 2.8919 and its pre-clipping gradient norm was 5.1309. [BiGRU training ledger](reports/phase6/matched-bigru-1000-budget_completed.json).

Transformer consumed the same number of D16 and new rows. Its development Recall@5 across the five scheduled evaluations was 12.98%, 12.48%, 15.89%, 18.16% and 20.96%. The endpoint measured Recall@1/3/10 of 10.66%/17.33%/26.55%, Hit@5 of 21.03%, MRR@10 of 0.1516 and nDCG@10 of 0.1782. Mean positive and explicit-negative cosine similarities were 0.4389 and 0.3146, and effective query rank was 39.29. Final batch loss was 2.7831 and the pre-clipping gradient norm was 6.0885. [Transformer training ledger](reports/phase6/matched-transformer-1000-budget_completed.json).

| Fixed endpoint | SHA-256 |
| --- | --- |
| `matched-bigru` | `8b83242f3853e6eba3047f581c383a2067cda37ff1b264ffbb849b4205e79189` |
| `matched-transformer` | `4d0931d3e72634c3cb7a5c1e88f7e9d804907f7a45207d792462eb80153dc4e6` |

## Seed 44 matched evaluation

The two CPU-reloaded endpoints cover the same 16,000 rows. The ordered row schedule SHA-256 is `b420e5841041a8dafe512a7e1581d71be73320cb985f4ba521f62e4ec3c5aba4`. Primary scoring took 70.06 seconds and continuity scoring took 64.41 seconds. Initial, resumable, best-development and endpoint files were all loaded and checked for each run. The best scheduled score for each arm came at the endpoint. [Paired evaluation and checkpoint inventory](reports/phase6/matched-evaluation.json).

| Replacement-development model | R@1 | R@3 | R@5 | R@10 | Hit@5 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiGRU initial | 5.81% | 9.31% | 11.46% | 15.05% | 11.65% | 0.0836 | 0.0988 |
| Transformer initial | 6.83% | 10.36% | 12.98% | 16.59% | 13.10% | 0.0952 | 0.1111 |
| BiGRU step 1,000 | 9.01% | 14.37% | 17.69% | 22.35% | 17.94% | 0.1291 | 0.1503 |
| Transformer step 1,000 | 10.66% | 17.33% | 20.96% | 26.55% | 21.03% | 0.1516 | 0.1782 |
| V3 Control | 16.85% | 24.86% | 29.57% | 35.33% | 29.82% | 0.2230 | 0.2531 |
| V3 Mined | 16.44% | 24.71% | 28.49% | 35.62% | 28.71% | 0.2202 | 0.2515 |
| V5-A | 16.36% | 24.83% | 29.68% | 35.35% | 29.94% | 0.2210 | 0.2516 |
| V5-B | 16.36% | 24.71% | 29.68% | 35.35% | 29.94% | 0.2210 | 0.2515 |
| Best V5B | 16.62% | 24.66% | 28.90% | 34.84% | 29.12% | 0.2204 | 0.2501 |
| Best V5C | 16.68% | 24.98% | 29.51% | 35.51% | 29.76% | 0.2231 | 0.2537 |
| BM25 L0 | 64.36% | 81.08% | 85.89% | 89.24% | 86.02% | 0.7384 | 0.7756 |
| BM25 L1 | 65.52% | 82.60% | 86.82% | 90.69% | 86.95% | 0.7518 | 0.7893 |

Transformer minus BiGRU was +3.27 percentage points Recall@5, with a paired 95% query-bootstrap interval of +1.15 to +5.50 points. At query level the Transformer improved recall on 202, regressed on 146 and tied on 1,369. Measured from the paired initial checkpoints, the trajectory gained 6.23 points for BiGRU and 7.98 points for Transformer. BiGRU finished roughly three minutes earlier through validation, and Transformer first exceeded BiGRU's final score at the 750-update measurement around 530 seconds. These timings reflect scheduled observations and their validation costs.

| Model | Query encoding median / p95 | Batched passages/s | Synthetic evidence R@5 / R@10 |
| --- | ---: | ---: | ---: |
| BiGRU endpoint | 2.46 / 4.33 ms | 1,187 | 86.25% / 93.75% |
| Transformer endpoint | 1.28 / 1.56 ms | 294 | 83.75% / 93.75% |
| V3 Control | 1.60 / 2.30 ms | 1,170 | 72.50% / 85.00% |

Query measurements use 60 selected short queries and include tokenization. Passage encoding uses batches and includes tokenization. On this run, Transformer processed about a quarter as many passages per second as BiGRU. Synthetic per-question coverage and development slices for numerical queries, long gold passages and low lexical overlap are available in the evaluation artifact. These automated slices do not establish separate paraphrase or multilingual capability.

| Dense model | Dense-exclusive gold pairs at depths 5 / 10 / 20 / 50 | Oracle union R@5 / R@10 / R@20 / R@50 |
| --- | --- | --- |
| BiGRU endpoint | 9 / 10 / 6 / 7 | 86.41% / 89.82% / 92.61% / 94.73% |
| Transformer endpoint | 13 / 12 / 12 / 14 | 86.64% / 89.93% / 92.96% / 95.14% |
| V3 Control | 18 / 15 / 12 / 17 | 86.90% / 90.07% / 92.96% / 95.31% |

Union coverage uses the combined BM25 L0 and dense candidate sets. Hybrid ranking was outside this experiment. Figures include [learning curves](reports/phase6b/plots/matched-seed44/learning-curves.png), [cosine distributions](reports/phase6b/plots/matched-seed44/cosine-distributions.png), [throughput](reports/phase6b/plots/matched-seed44/throughput.png), [ranking and resource diagnostics](reports/phase6b/plots/matched-seed44/ranking-and-resource-diagnostics.png) and [synthetic passage PCA](reports/phase6b/plots/matched-seed44/paired-synthetic-pca.png).

## Seed 45 replication and training-seed variability

| Run | Updates | Distinct rows | Update seconds | Seconds through final validation | Examples/s | Peak working set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `matched-bigru-s45` | 1,000 | 16,000 | 467.80 | 519.95 | 34.20 | 598.20 MiB |
| `matched-transformer-s45` | 1,000 | 16,000 | 577.08 | 701.50 | 27.73 | 764.71 MiB |

The verified paired exposure comprises 2,541 original D16 rows and 13,459 additional D100 rows. Fixed endpoint SHA-256 values are `f90f4747918e103d413d29d8c6381e0ecd13f2153ee886a57a21dc261b204304` for BiGRU and `bd79285cc6a53c84f23bf75bb35596e5800861c22a7d810f6785b7fbdeaa166f` for Transformer. [Seed 45 evaluation and inventory](reports/phase6b/matched-seed45-evaluation.json).

| Model | R@1 | R@3 | R@5 | R@10 | Hit@5 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiGRU seed 45 | 9.81% | 16.00% | 18.52% | 23.65% | 18.75% | 0.1384 | 0.1611 |
| Transformer seed 45 | 11.91% | 17.59% | 21.52% | 26.59% | 21.55% | 0.1599 | 0.1847 |
| BiGRU two-seed mean | 9.41% | 15.19% | 18.11% | 23.00% | 18.35% | 0.1338 | 0.1557 |
| Transformer two-seed mean | 11.29% | 17.46% | 21.24% | 26.57% | 21.29% | 0.1558 | 0.1815 |

Seed 45 yielded 193 Recall@5 wins, 145 losses and 1,379 ties for Transformer. The +3.00-point difference had a paired 95% query-bootstrap interval of +0.86 to +5.06 points. Across the two fixed seeds, the mean difference was +3.14 points, with a 95% paired query-bootstrap interval of +1.61 to +4.66 points. Sample standard deviations across training seeds were 0.59 points for BiGRU and 0.40 for Transformer. The sample standard deviation of the paired differences was 0.19 points. Two runs per architecture give a descriptive estimate of seed variability. [Cross-seed metrics](reports/phase6b/matched-two-seed-summary.json) and [paired endpoint plot](reports/phase6b/plots/matched-two-seed-recall5.png).

## Full D100 protocol replay

At update 1,000, both full-exposure runs' saved weights and consumed-row bitmaps exactly matched their separately trained seed-44 1,000-update endpoints. This check used CPU checkpoint reload and compared the weight-derived embedding records and exposure bytes.

The full BiGRU endpoint completed 6,250 updates in 2,841.51 seconds of optimizer work and 3,092.14 seconds through final validation. CPU reload verified a 100,000-entry bitmap with every row marked consumed. The scheduled fixed endpoint scored 34.05% Recall@5, 0.2567 MRR@10 and 0.2930 nDCG@10, versus 17.69%, 0.1291 and 0.1503 at the 1,000-update endpoint. The separately saved best-development checkpoint reached 34.88% Recall@5. The fixed endpoint SHA-256 is `b632f06a905023f1047568d52fd0d158e550a53c873b07e28ed8d06509ebbcff`. [Full BiGRU training ledger](reports/phase6/full-bigru-d100-6250-budget_completed.json).

The full Transformer completed the same update budget in 3,584.57 seconds of optimizer work and 4,218.61 seconds through final validation. The scheduled fixed endpoint and best-development checkpoint both reached 44.25% Recall@5, 0.3463 MRR@10 and 0.3868 nDCG@10, up from 20.96%, 0.1516 and 0.1782 at the 1,000-update endpoint. The fixed endpoint SHA-256 is `57b2e39ec6995a336bc72ec36cda1256fa4975dfbe2e6a267d7e113906a1264c`. [Full Transformer training ledger](reports/phase6/full-transformer-d100-6250-budget_completed.json).

| Architecture | Updates | Distinct rows | Examples/s | Sum of validation times | Peak working set | Final positive / negative cosine | Final effective query rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BiGRU | 6,250 | 100,000 | 35.19 | 235.15 s | 625.47 MiB | 0.4558 / 0.2778 | 42.36 |
| Transformer | 6,250 | 100,000 | 27.90 | 614.54 s | 796.88 MiB | 0.5085 / 0.3014 | 42.00 |

The Transformer took about 26% longer in optimizer work and 36% longer through final validation. It reached 39.54% Recall@5 at its 4,500-update validation around 50 minutes 46 seconds. The BiGRU endpoint at about 51 minutes 32 seconds reached 34.05%. This compares nearby scheduled observations under a similar clock budget. Effective query rank was similar, and the Transformer had the larger annotated cosine margin, 0.2071 versus 0.1780.

## Full D100 endpoint comparison

The paired evaluation verified 100,000 exposures and 100,000 unique rows per arm. Both saved bitmaps matched the complete first-epoch permutation, with ordered SHA-256 `7328feff49e36d887efcb0db8db929840426c972068f83001ddc05c8e54da5ac`. Primary evaluation took 72.21 seconds and continuity evaluation took 65.46 seconds. The evaluator's peak Windows working set was about 1.21 GiB. [Full evaluation and CPU checkpoint inventory](reports/phase6b/full-d100-evaluation.json).

| Model | R@1 | R@3 | R@5 | R@10 | Hit@5 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full BiGRU | 18.86% | 29.20% | 34.05% | 41.22% | 34.25% | 0.2567 | 0.2930 |
| Full Transformer | 26.99% | 38.63% | 44.25% | 51.96% | 44.50% | 0.3463 | 0.3868 |

Transformer minus BiGRU was +10.20 points of Recall@5, with a paired 95% query-bootstrap interval of +7.78 to +12.83 points, 331 query wins, 157 losses and 1,229 ties. Both passed the +2-point practical reference relative to V3 Control, by +4.48 and +14.68 points respectively, with higher MRR and nDCG. The full comparison has one training seed. Its query interval describes uncertainty over queries conditional on that seed. The legacy historical and supplementary continuity Recall@5 figures were 33.83% and 34.98% for BiGRU, and 50.00% and 43.98% for Transformer.

Mean batch loss was 2.3856 for BiGRU and 2.1063 for Transformer. Mean pre-clipping gradient norms were 4.5539 and 5.1631. The deterministic per-update ledger includes losses, gradient norms, cosine aggregates, component timings and unique row counts. The separately selected BiGRU best-development checkpoint came at step 6,000 (34.88% Recall@5, 0.2691 MRR@10 and 0.3030 nDCG@10). Transformer selected its step-6,250 weights.

| Model | Query encoding median / p95 | Batched passages/s | Synthetic evidence R@5 / R@10 |
| --- | ---: | ---: | ---: |
| Full BiGRU | 1.55 / 2.65 ms | 1,189 | 88.75% / 97.50% |
| Full Transformer | 1.28 / 1.65 ms | 292 | 80.00% / 95.00% |
| V3 Control | 1.65 / 3.11 ms | 1,168 | 72.50% / 85.00% |

Full Transformer indexed passages about four times more slowly than full BiGRU while its short-query sample had slightly lower measured median and p95 encoding times. The prototype checkpoint files, including optimizer state and history, were 8.71 MiB for BiGRU and 17.35 MiB for Transformer. Across 367 low-overlap queries, Recall@5 was 23.43% for full BiGRU and 30.25% for full Transformer, compared with 17.17% for V3 Control. The 23-query numerical proxy favored BiGRU at 34.78% versus 26.09%, illustrating how the overall improvement can hide regressions in small slices. The synthetic fixture favors BiGRU and includes question-level evidence coverage in the JSON. Human-judged terminology, paraphrase, numerical and cross-language effects remain unresolved.

| Dense model | Dense-exclusive gold pairs | Lexical-exclusive gold pairs | Both hit | Neither hit | Oracle union recall |
| --- | --- | --- | --- | --- | --- |
| Full BiGRU | 31 / 22 / 19 / 24 | 932 / 858 / 779 / 633 | 558 / 690 / 821 / 1,002 | 210 / 162 / 113 / 73 | 87.65% / 90.48% / 93.37% / 95.72% |
| Full Transformer | 53 / 49 / 34 / 36 | 780 / 698 / 628 / 508 | 711 / 847 / 970 / 1,125 | 187 / 134 / 98 / 61 | 88.97% / 92.09% / 94.24% / 96.42% |
| V3 Control | 18 / 15 / 12 / 17 | 997 / 951 / 895 / 759 | 495 / 596 / 705 / 875 | 223 / 169 / 120 / 80 | 86.90% / 90.07% / 92.96% / 95.31% |

Each cell lists depths 5, 10, 20 and 50. Shared successes and failures count queries, and the exclusive columns count gold query–passage pairs. The Transformer offers more evidence beyond BM25 L0 at all measured depths. The oracle union uses judged labels to score the combined candidate set. Production hybrid ranking was outside the protocol.

Figures are available for [learning against updates and elapsed time](reports/phase6b/plots/full-d100/learning-curves.png), [cosine distributions](reports/phase6b/plots/full-d100/cosine-distributions.png), [rank, MRR, memory and endpoint metrics](reports/phase6b/plots/full-d100/ranking-and-resource-diagnostics.png), [training and inference throughput](reports/phase6b/plots/full-d100/throughput.png), and [synthetic passage PCA](reports/phase6b/plots/full-d100/paired-synthetic-pca.png).

## Research decision and limits

Continue Transformer optimization as the primary retrieval research arm and keep BiGRU as the CPU indexing and synthetic evidence comparison. The full Transformer is the strongest research checkpoint on replacement development. It improved both overall retrieval and complementary gold coverage, while costing roughly four times as much passage-indexing time in this measurement. Replicate full exposure at a second seed and compare a parameter-matched configuration before attributing the gain specifically to self-attention. An independently authorized real-document adjudication would test whether the gain transfers. The original held-out exclusion for D100 is still unresolved. Neither model was deployed.

## Regression verification and artifacts

Backend regression passed with 155 tests and six optional MongoDB skips. Frontend regression passed with 18 tests, TypeScript, ESLint and production build. The Vite test and build initially failed to read their configuration under the Windows sandbox. They passed using the existing approved npm command prefixes. The serving checkpoint retained its preflight hash, CPU reload confirmed its 192-token cap, and the application still defaults to cached BM25 L0. The evaluator checked CPU load and distinct architecture-specific embedding records for the two research models.

Research changes are limited to `scripts/evaluate_embedding_v6.py`, `scripts/plot_embedding_v6.py`, the new `scripts/summarize_embedding_v6b.py`, `tests/test_transformer_v6.py` and this report. Generated files are the six ledgers under `reports/phase6/`, the first matched evaluation and plots under `reports/phase6/`, the preflight, second matched and full evaluations, cross-seed summary and plots under `reports/phase6b/`, and the six research run directories under `checkpoints/v6/`. All six runs completed without interruption. The original independent held-out file was untouched.

## Reproduction and interruption

Run from the repository root in PowerShell. Use a fresh run ID for a reproduction of an existing completed run. Run the arms sequentially.

```powershell
$python = '.venv\Scripts\python.exe'
& $python -u -m scripts.train_embedding_v6 --architecture bigru --run-id matched-bigru --stage matched --steps 1000 --lr 0.001
& $python -u -m scripts.train_embedding_v6 --architecture transformer --run-id matched-transformer --stage matched --steps 1000 --lr 0.001
& $python -u -m scripts.train_embedding_v6 --architecture bigru --run-id matched-bigru-s45 --stage matched --steps 1000 --lr 0.001 --init-seed 45 --order-seed 4243 --dropout-seed 1045
& $python -u -m scripts.train_embedding_v6 --architecture transformer --run-id matched-transformer-s45 --stage matched --steps 1000 --lr 0.001 --init-seed 45 --order-seed 4243 --dropout-seed 1045
& $python -u -m scripts.train_embedding_v6 --architecture bigru --run-id full-bigru-d100 --stage full --pool D100 --steps 6250 --lr 0.001
& $python -u -m scripts.train_embedding_v6 --architecture transformer --run-id full-transformer-d100 --stage full --pool D100 --steps 6250 --lr 0.001
```

Ctrl+C requests a checkpoint after the current update or scheduled validation. For an interrupted run, repeat its exact command with `--resume` appended. For example, the following command resumes an interrupted full Transformer run with its original budget and seeds.

```powershell
& $python -u -m scripts.train_embedding_v6 --architecture transformer --run-id full-transformer-d100 --stage full --pool D100 --steps 6250 --lr 0.001 --resume
```

Each pair can be scored after both fixed endpoints exist. The evaluator checks the saved exposure bitmap against the order independently regenerated from the frozen sampler and records the expected ordered row fingerprint. Checkpoint exposure records row membership. Ordered equivalence follows from the shared deterministic sampler and verified configuration rather than a separately logged sequence of observed row IDs.

```powershell
& $python -m scripts.evaluate_embedding_v6 --runs matched-bigru matched-transformer --continuity --output reports/phase6/matched-evaluation.json
& $python -m scripts.evaluate_embedding_v6 --runs matched-bigru-s45 matched-transformer-s45 --continuity --output reports/phase6b/matched-seed45-evaluation.json
& $python -m scripts.evaluate_embedding_v6 --runs full-bigru-d100 full-transformer-d100 --continuity --output reports/phase6b/full-d100-evaluation.json
& $python -m scripts.plot_embedding_v6 --bigru reports/phase6/matched-bigru-1000-budget_completed.json --transformer reports/phase6/matched-transformer-1000-budget_completed.json --evaluation reports/phase6/matched-evaluation.json --output-dir reports/phase6b/plots/matched-seed44
& $python -m scripts.plot_embedding_v6 --bigru reports/phase6/matched-bigru-s45-1000-budget_completed.json --transformer reports/phase6/matched-transformer-s45-1000-budget_completed.json --evaluation reports/phase6b/matched-seed45-evaluation.json --output-dir reports/phase6b/plots/matched-seed45
& $python -m scripts.plot_embedding_v6 --bigru reports/phase6/full-bigru-d100-6250-budget_completed.json --transformer reports/phase6/full-transformer-d100-6250-budget_completed.json --evaluation reports/phase6b/full-d100-evaluation.json --output-dir reports/phase6b/plots/full-d100
& $python -m scripts.summarize_embedding_v6b --evaluations reports/phase6/matched-evaluation.json reports/phase6b/matched-seed45-evaluation.json --output reports/phase6b/matched-two-seed-summary.json --plot reports/phase6b/plots/matched-two-seed-recall5.png
```

Use a fresh output file and plot directory when reproducing an existing evaluation. The checkpoint directory keeps separate initial, resumable, best-development and fixed-budget endpoints.
