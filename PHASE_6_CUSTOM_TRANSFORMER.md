# Phase 6 — Scratch Transformer and matched BiGRU protocol

## Executive summary

Phase 6 implements a **1,330,048-parameter custom Transformer** and the matched **578,432-parameter BiGRU** control. Both use random weights, the project tokenizer and the original contrastive loss. The optimizer, CPU and trainability pilots completed. The measured projection for a single matched 1,000-update pair was **22.2 minutes** including scheduled validation, above the predeclared 15-minute execution window. The meaningful architecture comparison and full-exposure runs are pending. Pilots establish a working pipeline and an execution estimate.

Production uses the existing V3 Control checkpoint and cached BM25 L0. The experiments use the verified Phase 5C D100 pool and replacement-development partition. The historical and supplementary queries are continuity diagnostics, given the inherited near matches described in Phase 5C. Replacement development is a repeatedly used development set. Original held-out exclusion for the expanded pool remains unverified, and that file was never opened or evaluated.

Sources of the research controls include the [historical benchmark](PHASE_1A_RETRIEVAL_BASELINE.md), [embedding manifest contract](PHASE_1B_STORAGE_RELIABILITY.md), [BM25 and hybrid study](PHASE_2_ADVANCED_RETRIEVAL.md), [Phase 4 synthetic evidence fixture](PHASE_4_EXPLAINABLE_RAG.md), [Phase 5A loss study](PHASE_5A_EMBEDDING_OPTIMIZATION.md), [Phase 5B architecture controls](PHASE_5B_ARCHITECTURE_OPTIMIZATION.md), and [Phase 5C data lineage](PHASE_5C_DATASET_SCALING.md).

## Motivation and architecture

Short continued training in Phase 5C changed Recall@5 by less than a tenth of a percentage point. That result supports testing capacity and inductive bias using a fresh, matched initialization protocol. It does not settle the value of more data exposure. The Transformer changes both architecture and capacity relative to the BiGRU. Mature V3 and V5 checkpoints provide context in retrieval tables.

```mermaid
flowchart LR
  A["Custom NFC byte-level BPE"] --> B["Prefix cap 192 and dynamic padding"]
  B --> G["64D token lookup and packed BiGRU, 64 per direction"]
  B --> T["128D token lookup + learned absolute positions"]
  T --> T1["Independent encoder block 1"]
  T1 --> T2["Independent encoder block 2"]
  G --> M["Length-masked mean"]
  T2 --> M
  M --> P["128D linear projection and L2 normalization"]
  P --> C["Shared-weight query/passage cosine retrieval"]
```

```mermaid
flowchart LR
  X["Contextual tokens"] --> A["4 bidirectional heads, 32D per head"]
  X --> R1["Residual add + LayerNorm"]
  A --> R1
  R1 --> F["128 → 256 → 128 GELU feed-forward"]
  R1 --> R2["Residual add + LayerNorm"]
  F --> R2
```

For valid token position (t), the input is the sum of its learned token embedding and learned absolute position embedding. Positions use a normal distribution with standard deviation 0.02. The token table, attention projections, feed-forward weights, layer norms and retrieval projection use PyTorch module initialization. The padding row starts at zero. Both encoder layers are constructed independently from the random stream, avoiding identical cloned weights. Dropout is 0.2 in both architectures. Each Transformer block uses PyTorch's post-norm encoder layer.

Each attention head computes scaled dot-product attention with a divisor of `sqrt(32)`. A key-padding mask excludes all positions at or beyond the valid length from every head. Attention is bidirectional across valid tokens. Padded query positions are excluded from the final mean. After masked mean pooling, a 128D linear projection is normalized to unit L2 norm. Byte-BPE uses the unchanged UNK fallback for an empty tokenization, and model input rejects invalid lengths. Tests check that valid outputs agree for padding width and padding token ID changes. Attention weights are internal pooling and interaction quantities.

| Transformer component | Parameters |
| --- | ---: |
| Token embeddings | 1,024,000 |
| Learned positions | 24,576 |
| Two independent encoder layers | 264,960 |
| Output projection | 16,512 |
| **Total** | **1,330,048** |

A future near-parameter-matched Transformer could use width 64, four 16D heads and FFN width 128 while keeping 128D output and 192 positions. Its theoretical count is 599,552. That setting was not trained.

## Data, objective and controls

The Phase 5C memory-mapped cache provides uint16 tokens and row/field offsets. It validates the dataset, tokenizer and cache fingerprints, pads only to the longest sequence in each batch, and supplies the full-pool known-positive map. The original V3 objective gives an anchor all known positives among the batch's positive columns and masks its known positives from explicit-negative columns. With logits (s_{ij}=q_i^\top p_j/0.1), the loss is the mean of the eligible-column logsumexp minus the known-positive logsumexp. Duplicate columns follow the original V3 objective. Each encoder shares weights across the query, positive and negative passes.

The matched pair uses **D100**, batch size **16**, cap **192**, AdamW weight decay **0.01**, gradient clip **1.0**, and temperature **0.1**. Initialization seed is **44**, independent data-order seed is **4242**, and the dropout stream begins at seed **1044** after initializing the model. Equal seeds do not imply identical masks across different model shapes. The evaluation validates that the endpoints consumed the same training rows. No pretrained weights or token embeddings are loaded.

The known replacement boundary is the same Phase 5C set of 2,000 triplets and 1,717 distinct queries, protected against D100 under the documented exact and near-match rules. Recall uses its full unique passage pool. It is protected from known training inputs under that screening rule, while semantic duplicates below the threshold remain possible. Neither the tokenizer nor the dataset files were modified.

## Optimization and trainability pilots

The [pilot plan](reports/phase6/pilot-plan.json) fixed three common learning rates, two threads and 12 updates at each rate per architecture. Selection used relative loss reduction on the same 16 authorized training rows. No development score entered the decision. The selected common rate is **0.001 constant**, with **no warm-up or schedule**. Warm-up and decay are future controlled ablations. [Optimizer selection](reports/phase6/selected-optimizer.json)

| Common LR | BiGRU relative fixture loss decrease | Transformer relative fixture loss decrease |
| ---: | ---: | ---: |
| 0.0001 | 11.10% | 57.27% |
| 0.0003 | 34.80% | 96.31% |
| 0.001 | 92.24% | 99.46% |

| 24-update overfit diagnostic | BiGRU | Transformer |
| --- | ---: | ---: |
| Unique training rows | 16 | 16 |
| Training fixture loss, initial → final | 2.8352 → 0.0184 | 2.4772 → 0.0058 |
| Training fixture Recall@5, initial → final | 68.75% → 100.00% | 56.25% → 100.00% |
| Positive-minus-negative cosine margin | 0.0422 → 0.7303 | 0.0688 → 0.8667 |

Both models changed their weights and had positive finite pre-clipping gradient norms. The training-only fixture uses the positive labels present among its candidate passages. Repeated exposure to the same 16 rows tests implementation trainability, so these scores have no generalization interpretation.

## CPU pilot and budget decision

The machine ran CPU PyTorch 2.15.0 with no CUDA. It has four physical cores and eight logical CPUs, with about 4.37 GiB available RAM and 52.71 GiB available disk at audit. The environment initially reported four Torch threads. The measured protocol set two threads for both models. Four-thread scaling was not profiled.

Each throughput pilot consumed **256 unique D100 examples in 16 updates**. Between updates, the optimizer reports loss and gradient norms along with forward, backward and optimizer times. Token cache preparation had already been measured in Phase 5C. Here the trainer measured opening and validating that existing cache separately from per-batch preparation.

| Measured engineering pilot | BiGRU | Transformer |
| --- | ---: | ---: |
| Updates elapsed | 7.98 s | 10.41 s |
| Mean seconds/update | 0.499 | 0.651 |
| Examples/s | 32.08 | 24.59 |
| Mean batch preparation/update | 1.95 ms | 2.07 ms |
| Mean forward and contrastive loss/update | 135.69 ms | 473.64 ms |
| Mean backward and clipping/update | 348.96 ms | 164.70 ms |
| Mean optimizer step/update | 4.09 ms | 9.65 ms |
| Existing token cache open and verification | 1.12 s | 1.28 s |
| Mean full development evaluation | 10.37 s | 26.69 s |
| Windows process peak working set | 536.0 MiB | 707.8 MiB |

The paired updates consumed **41 D16 and 215 newly acquired rows** per arm. No token cache rebuild occurred in the pilots. The timings come from short sequential runs and cover the data shapes observed in their shared prefix.

| Budget | BiGRU from pilot rate | Transformer from pilot rate |
| --- | ---: | ---: |
| 1,000 updates, update time only | 8.31 min | 10.84 min |
| 1,000 updates plus five validations | 9.18 min | 13.07 min |
| D50 full exposure, 3,125 updates, update time only | 26.0 min | 33.9 min |
| D100 full exposure, 6,250 updates, update time only | 52.0 min | 67.8 min |

These are engineering projections from a short prefix, with wall clock and validation costs likely to vary over longer runs. The nominal Stage B counts are **1,000 updates and 16,000 distinct D100 rows per arm**, with evaluation at 0, 250, 500, 750 and 1,000. Full D50 uses 3,125 updates. Full D100 requires a complete epoch and a checkpoint bitmap covering 100,000 distinct rows. Both plans use one seed pair first, with further seed pairs separate. Equal updates measure sample efficiency while matched elapsed time can be evaluated from the scheduled trajectory. No equal-time comparison has been completed. [Frozen training protocol and budget gate](reports/phase6/training-plan.json)

With validation every 250 steps, extrapolated D100 wall times before checkpoint I/O are approximately **56.5 minutes for BiGRU** and **79.3 minutes for Transformer**.

## Pilot retrieval, diagnostics and costs

The primary corpus has 1,717 queries and 2,923 distinct passages. Recall uses every labeled positive per query. The complete artifact contains Recall@1/3/5/10, Hit@5, MRR@10, nDCG@10, per-query wins/losses, bootstrap intervals, encoding and continuity diagnostics. [Frozen pilot evaluation](reports/phase6/pilot-evaluation.json)

| Method | Replacement R@5 | Replacement MRR@10 | Replacement nDCG@10 | Historical R@5 | Supplementary R@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 L0 | 85.89% | .7384 | .7756 | 86.67% | 83.31% |
| BM25 L1 | 86.82% | .7518 | .7893 | 87.00% | 86.46% |
| V3 Control | 29.57% | .2230 | .2531 | 29.00% | 28.99% |
| V3 Mined | 28.49% | .2202 | .2515 | 29.33% | 29.14% |
| V5-A | 29.68% | .2210 | .2516 | 29.33% | 28.42% |
| V5-B | 29.68% | .2210 | .2515 | 29.33% | 28.54% |
| Best V5B | 28.90% | .2204 | .2501 | 29.67% | 28.60% |
| Best V5C | 29.51% | .2231 | .2537 | 28.67% | 29.02% |
| Scratch BiGRU, initial | 11.46% | .0836 | .0988 | See artifact | See artifact |
| Scratch BiGRU, 16 updates | 10.97% | .0849 | .0977 | 10.67% | 10.22% |
| Scratch Transformer, initial | 12.98% | .0952 | .1111 | See artifact | See artifact |
| Scratch Transformer, 16 updates | 10.65% | .0781 | .0923 | 9.67% | 11.00% |

The 16-update Transformer minus BiGRU difference was **−0.32 percentage points**, with 107 wins and 113 losses by query-level Recall@5. The fixed-seed paired 95% bootstrap interval was **−1.95 to +1.43 points**. Both pilot runs improved the mean development cosine margin while their Recall@5 point estimates declined. BiGRU margin went from .0382 to .0484 and effective query rank from 43.50 to 41.85. Transformer margin went from .0608 to .0738 and effective rank from 49.94 to 42.07. Effective rank is the exponential entropy of the centered-query covariance eigenvalues. The change is descriptive. No training-seed variance is available for the engineering comparison.

| Endpoint | Query median / p95 | Passage encoding/s | Full checkpoint |
| --- | ---: | ---: | ---: |
| V3 Control | 1.67 / 2.50 ms | 1,208 | 2.21 MiB |
| Scratch BiGRU pilot | 1.58 / 2.44 ms | 1,102 | 6.81 MiB |
| Scratch Transformer pilot | 1.38 / 2.28 ms | 276 | 15.43 MiB |

The measurements include tokenization. Single-query timings use 60 selected examples, while passage timings use batches of up to 64. The short-query figures do not extrapolate to long documents. The evaluator's working-set maximum across both corpora and all models was about 1.04 GiB. Full checkpoint sizes include optimizer state for the two research models.

### Candidate complementarity and synthetic documents

Across depths 5/10/20/50, mature V3 Control had **18/15/12/17** exclusive gold query–passage pairs beyond BM25 L0 on replacement development. Pilot BiGRU had **5/3/2/3**, and pilot Transformer had **7/7/5/6**. The artifact also includes lexical-only and shared outcomes, and oracle unions. At depth five, union recall was 86.90%, 86.18% and 86.29% respectively. These exploratory figures describe candidate coverage under observed labels. They do not establish a hybrid ranking result, and the meaningful endpoint complementarity comparison is pending.

| Phase 4 synthetic document fixture | Evidence-group R@5 | Evidence-group R@10 |
| --- | ---: | ---: |
| V3 Control | 72.50% | 85.00% |
| Scratch BiGRU, 16 updates | 81.25% | 96.25% |
| Scratch Transformer, 16 updates | 68.75% | 82.50% |

The fixture contains 24 passages and 48 synthetic or draft questions. The randomly initialized BiGRU itself scored 80.00% at five before training, illustrating why this compact fixture cannot establish real-world quality. It includes technical terms, numerical questions, paraphrases and cross-language cases. Subgroup samples are too small for stable category conclusions. The evaluator preserves per-question evidence-group coverage for follow-up review.

Plots use the same endpoint pair and include [learning curves](reports/phase6/pilot-plots/learning-curves.png), [cosine distributions](reports/phase6/pilot-plots/cosine-distributions.png), [throughput](reports/phase6/pilot-plots/throughput.png) and [PCA on identical synthetic passages](reports/phase6/pilot-plots/paired-synthetic-pca.png). The early pilot has only initial and endpoint retrieval snapshots. The plot uses wall time spent in updates, excluding validation. Each PCA fit is independent and displays geometry only.

## Checkpoints and interruption

Artifacts live in `checkpoints/v6/<run-id>`. The trainer writes separate initial, resume, best-validation and fixed-endpoint checkpoints. Optimizer and scheduler state, Torch and Python RNG, row exposure bitmap, data and tokenizer fingerprints, architecture, initialization, step and diagnostics are stored. This protocol records a null scheduler. Resume restores the existing optimizer and RNG state and refuses incompatible arguments. The research identity hashes model weights and records architecture and preprocessing. The Transformer and BiGRU spaces differ even though both output 128D vectors.

| CPU-reloaded pilot endpoint | File SHA-256 |
| --- | --- |
| `checkpoints/v6/pilot-bigru/endpoint.pt` | `ceb604d862c393915ddec7d6a1bf9b5e2879dd36e2ff86d143a647279e6a179a` |
| `checkpoints/v6/pilot-transformer/endpoint.pt` | `2497d259556b009fc953a5d67c1c1960a27e7ca433471b39167a93776cc4f140` |

Progress logs report checkpoint path, update count, loss, learning rate, examples/s, elapsed update time and estimated remaining update time. The default save interval is 100 updates. Ctrl+C requests a safe stop after the current update or validation operation and saves `resume.pt`. A hard termination can lose work since the last save. The evaluator accepts only completed matched endpoint pairs for paired comparison.

## Exact PowerShell commands

Run from the repository root with the existing virtual environment. The original run IDs are immutable. Use fresh IDs for reproductions. The two pilot commands evaluate the full replacement corpus at step zero and the pilot endpoint.

```powershell
.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture bigru --run-id repro-pilot-bigru --stage throughput --steps 16 --lr 0.001
.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture transformer --run-id repro-pilot-transformer --stage throughput --steps 16 --lr 0.001

.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture bigru --run-id matched-bigru --stage matched --steps 1000 --lr 0.001
.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture transformer --run-id matched-transformer --stage matched --steps 1000 --lr 0.001

.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture bigru --run-id full-bigru-d100 --stage full --pool D100 --steps 6250 --lr 0.001
.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture transformer --run-id full-transformer-d100 --stage full --pool D100 --steps 6250 --lr 0.001
```

For a full D50 pair, substitute `--pool D50 --steps 3125` and unique D50 run IDs. A second seed pair uses the same new `--init-seed`, `--order-seed` and `--dropout-seed` in both arms, with distinct run IDs. Restore the original arguments on resume.

```powershell
.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture bigru --run-id matched-bigru --stage matched --steps 1000 --lr 0.001 --resume
.venv\Scripts\python.exe -u -m scripts.train_embedding_v6 --architecture transformer --run-id full-transformer-d100 --stage full --pool D100 --steps 6250 --lr 0.001 --resume

.venv\Scripts\python.exe -m scripts.evaluate_embedding_v6 --runs matched-bigru matched-transformer --continuity --output reports/phase6/matched-evaluation.json
.venv\Scripts\python.exe -m scripts.plot_embedding_v6 --bigru reports/phase6/matched-bigru-1000-budget_completed.json --transformer reports/phase6/matched-transformer-1000-budget_completed.json --evaluation reports/phase6/matched-evaluation.json --output-dir reports/phase6/matched-plots
```

The optimization pilots use `--stage optimization --steps 12` and LR 0.0001, 0.0003 or 0.001. The trainability diagnostic uses `--stage overfit --steps 24 --lr 0.001`. The fixed optimizer and main plan can be generated with `scripts.freeze_embedding_v6 choose` and `scripts.freeze_embedding_v6 freeze` using the named ledgers documented in the plan. Plan and report files use exclusive creation.

## Tests and files

Full regression results were **154 backend passes**, **six optional MongoDB skips**, **18 frontend passes**, and passing TypeScript, ESLint and production build. The new tests cover independent initialization, actual parameter count, bidirectional attention, positional signal, valid-length and padding behavior, finite gradients, deterministic replay with restored optimizer and RNG for both architectures, checkpoint and embedding identities, data path rejection and retrieval scoring. CPU reload and same-row coverage were also checked by the completed pilot evaluator.

New code is in `src/model/transformer_v6.py`, `scripts/v6_common.py`, `scripts/train_embedding_v6.py`, `scripts/evaluate_embedding_v6.py`, `scripts/freeze_embedding_v6.py`, `scripts/plot_embedding_v6.py` and `tests/test_transformer_v6.py`. Research helpers `scripts/train_embedding_v5.py`, `scripts/evaluate_embedding_v5b.py` and `scripts/evaluate_embedding_v5c.py` gained optional diagnostics or encoder injection. Generated ledgers, plans, plots and evaluation are in `reports/phase6/`. No dependency was installed. Git still has no tracked baseline.

## Interpretation and next step

Complete the frozen D100 Stage B pair first and replicate it with a second matched seed. Inspect both update and elapsed-time trajectories, then allocate a separately scheduled full-exposure budget. Wider architecture capacity, incomplete passage judgments, and the reused development corpus limit any scientific claim. Phase 4 is synthetic or draft evidence. It does not establish real-document or multilingual semantic retrieval accuracy. The original held-out boundary requires separate verification before evaluation of expanded checkpoints there.
