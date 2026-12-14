# Phase 7 — Knowledge distillation

All eight full D100 continuation runs finished across two architectures and two seeds. The BiGRU gained 0.46 Recall@5 points on average from distillation beyond its matched supervised controls, below the predeclared two-point milestone. Compact Transformer gained −0.16 points on the same comparison. Additional supervised exposure explained most of the improvement over the original students. Both architectures remain independently loadable, and the best experimental endpoint was the seed-44 supervised compact Transformer at 47.52% Recall@5.

## Research question and frozen inputs

The experiment measures whether a fixed custom Transformer improves a mature lightweight student beyond the gains from another supervised D100 epoch. The teacher is `checkpoints/v6/full-transformer-d100/endpoint.pt`, verified SHA-256 `57b2e39ec6995a336bc72ec36cda1256fa4975dfbe2e6a267d7e113906a1264c`. It has 1,330,048 parameters and scored 44.25% Recall@5 on replacement development. The teacher runs on CPU, with evaluation mode, frozen parameters and inference mode. The BiGRU has 578,432 parameters and the compact Transformer has 599,552. All architectures output L2-normalized 128-dimensional vectors. [Phase 6C report](PHASE_6C_COMPACT_TRANSFORMER.md).

| Student | Seed 44 initialization | Seed 45 initialization |
| --- | --- | --- |
| BiGRU | `checkpoints/v6/full-bigru-d100/endpoint.pt` | `checkpoints/v6/full-bigru-d100-s45/endpoint.pt` |
| Compact | `checkpoints/v6/full-transformer-compact-d100-s44/endpoint.pt` | `checkpoints/v6/full-transformer-compact-d100-s45/endpoint.pt` |

The experiment reuses the Phase 5C D100 training manifest, compact token cache, tokenizer and 192-token cap. The replacement-development corpus is reserved for evaluation. The original independent held-out file remains outside the protocol. Each principal pair resets AdamW, retains weight decay 0.01, clips gradients at 1.0 and uses two CPU threads and batch size 16. The continuation row-order seeds are 7044 and 7045 and the dropout seeds are 1744 and 1745. Each full arm targets 6,250 updates with evaluation at step zero and every 250 updates. The original trained weights are identical across the two treatments within each pair.

## Objective and candidate masking

For anchor i, the V3 candidate columns are the batch positives then the batch explicit negatives. Positive columns remain eligible and an explicit-negative column is excluded when the passage is a known positive of anchor i. Duplicate columns retain their historical weighting. Let P be the teacher candidate distribution and Q the student candidate distribution after limiting both to the same mask. The supervised term remains the original multi-positive contrastive loss.

```text
P = softmax(teacher_cosine / (0.1 × T))
Q = softmax(student_cosine / (0.1 × T))
KD = T² × mean_anchors[Σ P × (log P − log Q)]
Loss = (1 − alpha) × V3 + alpha × KD
```

The V3 temperature is 0.1. The additional distillation temperature T is 2.0. Alpha is zero for supervised control and 0.5 for distillation. The KL calculation zeroes disallowed terms after masked log-softmax so excluded positions have finite contributions and zero gradient. Teacher tensors are detached and student and teacher coordinates are used only within their own embedding spaces. Teacher rankings are soft targets. Training diagnostics distinguish labeled positive top-1 from top-1 on the anchor's annotated negative. Other candidate identities remain unjudged for that anchor.

## Teacher cache and pilots

```mermaid
flowchart LR
    D100[Frozen D100 training rows] --> T[Frozen custom Transformer]
    T --> M[FP32 row and role mmap cache]
    D100 --> S[Student encoder]
    M --> R[Teacher batch cosine distributions]
    S --> Q[Student batch cosine distributions]
    R --> KL[Masked ranking KL]
    Q --> KL
    Q --> V3[Original supervised V3 loss]
    KL --> U[Student-only optimizer]
    V3 --> U
```

The teacher stores separate FP32 arrays for queries, positives and negatives keyed by the frozen source row ordinal. This preserves role and candidate order directly, including repeated texts, at about 154 MB before metadata. Batches are bounded at 64 rows. A progress record advances only after all arrays are flushed. Re-running cache construction resumes from that record. Final manifests pin teacher, tokenizer, dataset, shape, model settings and individual file checksums. Four sampled training batches are checked against direct teacher inference before publishing the final manifest. This cache is research-only and absent from checkpoints and inference paths.

The learning-rate rule is frozen before running the pilots. For each of 0.0001, 0.0003 and 0.001, both arms receive 24 updates on a fixed training batch. Select the largest rate with finite nonzero gradients in both arms, lower training-fixture supervised loss in both and lower unscaled KL in the KD arm. The primary milestones are +2 Recall@5 points over matched supervised continuation, supportive changes in MRR@10 and nDCG@10, and gains in both seeds. A secondary milestone is closing half the original student's gap to the fixed teacher. [Pilot protocol](reports/phase7/pilot-protocol.json).

Cache construction took **655.07 seconds** and used **153,600,384 bytes** for its three arrays. The largest sampled difference from direct teacher cosine computation was **1.79 × 10⁻⁷**. All six pilot arms passed their stability criteria. At the selected learning rate of 0.001, supervised loss on the fixed fixture fell from 1.6614 to 0.0208 in the control and to 0.1270 in the KD arm. KD reduced raw KL from 0.3523 to 0.2575, while control ended at 0.7379. The frozen rule chose the highest stable rate using training-only outcomes. [Cache manifest](reports/phase7/teacher-cache-manifest.json) · [Principal protocol](reports/phase7/protocol.json).

## Principal BiGRU results

All four BiGRU continuation arms completed 6,250 updates and 100,000 distinct D100 exposures. CPU-loaded checkpoint bitmaps match the independently regenerated row orders. The expected ordered SHA-256 was `a5c368e31cc0ce7c933956853bae2d1566de39b8277086ef1aef6de2dd8801ac` for seed 44 and `5915b87b733c0a0a66c851457e4f0b215e62b8e7a7be5009da27eeef9b4cab3a` for seed 45. Original, resume, best-development and fixed endpoint identities are recorded separately. [Full BiGRU evaluation](reports/phase7/bigru-evaluation.json).

| Seed and treatment | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Hit@5 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 original | 18.86% | 29.20% | 34.05% | 41.22% | 34.25% | .2567 | .2930 |
| 44 supervised | 23.67% | 35.28% | 40.93% | 49.58% | 41.12% | .3149 | .3571 |
| 44 distilled | 23.96% | 36.13% | 42.07% | 49.79% | 42.28% | .3171 | .3594 |
| 45 original | 21.03% | 29.38% | 34.48% | 41.17% | 34.71% | .2713 | .3036 |
| 45 supervised | 24.10% | 37.46% | 42.40% | 49.74% | 42.57% | .3231 | .3640 |
| 45 distilled | 24.01% | 36.56% | 42.18% | 49.43% | 42.52% | .3221 | .3621 |
| Teacher | 26.99% | 38.63% | 44.25% | 51.96% | 44.50% | .3463 | .3868 |

Across two seeds, supervised reached 41.67% Recall@5 (seed SD 1.04 points) and KD reached 42.13% (seed SD 0.08). The paired improvement was **+0.46 points**, with a conditional 95% paired query-bootstrap interval of **−0.64 to +1.61 points**, paired seed SD 0.96 points and fixed-seed query wins/losses/ties of 176/153/1,388. Mean MRR@10 moved from .3190 to .3196, and nDCG@10 from .36055 to .36075. Gain direction differed by seed, and the experiment missed its +2-point practical milestone. Supervised continuation alone improved the original students by a mean 7.40 points, compared with 7.86 points for total KD continuation.

KD closed 78.63% and 78.81% of the original students' gaps to the teacher. Ordinary continuation closed 67.45% and 81.06%, so the incremental gap closure attributable to KD was +11.18 and −2.25 percentage points of the original gaps. The distilled students exceeded the 40% aspiration, as did both supervised controls. The best principal fixed endpoint is the seed-45 supervised BiGRU at 42.40%.

| Seed | Teacher hits missed by original | Recovered by supervised | Recovered by KD | Teacher miss, supervised hit, KD miss |
| --- | ---: | ---: | ---: | ---: |
| 44 | 329 | 97 | 117 | 43 |
| 45 | 328 | 114 | 128 | 44 |

These conditional counts show that KD recovered more teacher-only cases, even though the overall relevance benefit was small. The last column identifies possible teacher-error imitation, without establishing causation. The artifact includes per-query ranks and low-lexical-overlap and numerical proxy slices. Sparse judgments prevent strong claims about rare terminology or unjudged passage relevance.

| Model | Exclusive gold beyond BM25 L0 at 5 / 10 / 20 / 50 | Synthetic evidence R@5 / R@10 |
| --- | --- | --- |
| 44 original | 31 / 22 / 19 / 24 | 88.75% / 97.50% |
| 44 supervised | 36 / 32 / 28 / 32 | 85.00% / 97.50% |
| 44 distilled | 44 / 41 / 36 / 37 | 91.25% / 95.00% |
| 45 original | 35 / 33 / 31 / 29 | 87.50% / 95.00% |
| 45 supervised | 47 / 36 / 34 / 31 | 90.00% / 96.25% |
| 45 distilled | 50 / 38 / 35 / 34 | 87.50% / 95.00% |
| Teacher | 53 / 49 / 34 / 36 | 80.00% / 95.00% |

KD added more dense-exclusive gold at every tested depth than its same-seed control. The evaluation records lexical-exclusive counts, shared outcomes, and oracle union recall. A candidate union uses known labels for scoring. Deployment hybrid ranking requires a separate experiment. Synthetic evidence Recall@5 improved under KD at seed 44 and regressed at seed 45. Contrasting teacher and student cases with retrieved passages and blank human relevance fields are preserved in the evaluation's `synthetic_review_draft`. The Phase 6C review packet remains untouched.

The seed-44 distilled student loaded and ran independently in an isolated benchmark with **1,223 passages/s**, median/p95 query encoding **1.58/2.37 ms**, and **415.3 MiB** process peak working set. Its FP32 parameters occupy 2,313,728 bytes. The research checkpoint including optimizer and history occupies 10,012,700 bytes. In the shared evaluation, both distilled BiGRUs encoded approximately 1,136–1,173 passages/s, consistent with the original students' 1,165–1,184 passages/s. Query encoding remained in the same range. The student contains only its own weights and optimizer state. [Isolated CPU measurements](reports/phase7/bigru-isolated-inference.json) · [BiGRU learning plots](reports/phase7/plots/bigru).

| BiGRU run | Update seconds | Seconds through final validation | Training peak working set | Endpoint SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Seed 44 supervised | 2,869.7 | 3,119.4 | 772.8 MiB | `1aa6e0c837e39c0f4df7f044feff05cf11f6ae0e20c2fc98b48e236a4bf2f7e3` |
| Seed 44 distilled | 2,865.2 | 3,114.1 | 768.8 MiB | `1104e3f4e629d1cb9ee742e26cc41c78bff8e6d49470db9d8cfb54b95ba5b694` |
| Seed 45 supervised | 2,982.1 | 3,233.4 | 772.8 MiB | `698dedc62ef553e0b3aff0a613ca101f92d64b0b48cccb9c4819616af6f18d28` |
| Seed 45 distilled | 2,914.4 | 3,169.8 | 764.7 MiB | `a75d86775b2222caf78bfdffe4b4d43f1a4a4234a18e9c14c30e477eb4950ac0` |

A seed-44 scoring run briefly overlapped seed-45 supervised training. Interpret the wall-time differences as workstation observations. Cached score access averaged about 0.18–0.21 ms per update. The teacher's top-ranked candidate was a labeled positive for 65.8–65.9% of training anchors and the anchor's own labeled negative for 12.3%. The other candidates may include unjudged positives and explicit negatives from other anchors. The teacher's mean own positive–negative margin was 0.2319 and mean softened entropy was about 2.800 nats. BiGRU raw KL averaged 0.4165/0.4187 in control versus 0.3533/0.3553 in KD. Top-1 agreement rose from 46.2%/45.7% to 48.6%/47.9%. The increase in imitation was larger and more consistent than the change in retrieval.

## Secondary compact Transformer study

All four compact continuations completed 6,250 updates and consumed every D100 row. CPU reload verified the same ordered row fingerprints as the principal seed pairs.

| Seed | Original R@5 | Supervised R@5 | KD R@5 | Supervised / KD MRR@10 | Supervised / KD nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 44 | 36.45% | 47.52% | 46.35% | .3727 / .3667 | .4124 / .4046 |
| 45 | 35.90% | 45.52% | 46.37% | .3592 / .3678 | .3992 / .4064 |

Mean Recall@5 was 46.52% for control and 46.36% for KD, a paired difference of **−0.16 points** with query-bootstrap interval **−1.43 to +1.11 points** and seed SD of the differences 1.43 points. KD recovered 160 and 148 teacher-only original misses, versus 152 and 133 under supervision. Both treatments exceeded the fixed teacher on replacement development. Seed-44 KD added 57/42/36/36 exclusive gold pairs beyond BM25 at depths 5/10/20/50 versus 54/44/36/33 for control. Seed-45 KD added 58/42/41/39 versus 55/44/36/35. Synthetic evidence Recall@5 for compact control/KD was 95.00%/91.25% and 83.75%/87.50%, with corresponding Recall@10 of 98.75%/98.75% and 96.25%/96.25%. [Compact evaluation](reports/phase7/compact-evaluation.json) · [Compact plots](reports/phase7/plots/transformer-compact).

| Compact run | Update seconds | Seconds through final validation | Peak working set | Endpoint SHA-256 |
| --- | ---: | ---: | ---: | --- |
| 44 supervised | 2,357.53 | 2,805.64 | 870.6 MiB | `4728b5d15906031a83df24595b29c593b1cde5679ae7d883c745a90504099e07` |
| 44 KD | 2,353.13 | 2,802.12 | 867.9 MiB | `e31b1fe05b5814a7f1c47c4402595e2a112a796cf2781d829016f270250f0f28` |
| 45 supervised | 2,310.69 | 2,758.33 | 865.4 MiB | `af06112190cec1ee7b28fd67cc9acb33156e59f411a7212ee2b3a45d3d444c20` |
| 45 KD | 2,328.19 | 2,772.97 | 866.9 MiB | `7b4dfcac87f762e95f553fda65931670662f7275bf797b8cc6ddcef88fce4335` |

Seed-44 supervised compact isolated inference reached **437 passages/s**, **1.20/1.40 ms** median/p95 query encoding and **498.2 MiB** process peak working set. It retains 599,552 parameters in 2,398,208 raw FP32 bytes. Its full research endpoint occupies 10,304,541 bytes. The BiGRU is preferable when batched indexing throughput matters most, and compact continuation offers higher development retrieval with slower indexing. [Isolated compact measurements](reports/phase7/compact-isolated-inference.json).

## Verification and limitations

Backend regression finished with 163 passes and six optional MongoDB skips. All 18 frontend tests passed, as did TypeScript, ESLint and the production build. Local Ollama generated the expected response using the already-installed `qwen2.5:3b` and a synthetic prompt. The teacher and serving checkpoint hashes remained unchanged, no research checkpoint was activated, and the original held-out file was untouched. The 192-token serving cap and BM25 L0 default remain in place. The results use two training seeds and a development corpus repeatedly used for research. Original held-out exclusion for D100 remains unverified, and synthetic evidence results establish neither human-adjudicated real-document performance nor production hybrid ranking quality.

New research code is in `scripts/teacher_cache_v7.py`, `scripts/train_embedding_v7.py`, `scripts/evaluate_embedding_v7.py`, `scripts/plot_embedding_v7.py` and `tests/test_embedding_v7.py`. Shared checkpoint loading and training hooks were added in `scripts/v6_common.py` and `scripts/train_embedding_v6.py`. Checkpoints are under `checkpoints/v7/` and protocols, ledgers, evaluation inventories and plots are under `reports/phase7/`. The full models and their embedding spaces remain research artifacts. No full run required interruption recovery.

## Reproduction and resume

Run from the repository root. Wait for each trainer to finish before starting the next. The cache builder resumes its own staged files automatically.

```powershell
$python = '.venv\Scripts\python.exe'
& $python -u -m scripts.teacher_cache_v7
foreach ($rate in 0.0001,0.0003,0.001) {
  foreach ($arm in 'control','kd') {
    & $python -u -m scripts.train_embedding_v7 --pilot-rate $rate --arm $arm
    if ($LASTEXITCODE -ne 0) { throw 'Pilot failed' }
  }
}
& $python -m scripts.train_embedding_v7 --freeze
foreach ($seed in 44,45) {
  foreach ($arm in 'control','kd') {
    & $python -u -m scripts.train_embedding_v7 --architecture bigru --seed $seed --arm $arm
    if ($LASTEXITCODE -ne 0) { throw 'Training did not finish' }
  }
}
& $python -m scripts.evaluate_embedding_v7 --architecture bigru --seeds 44 45 --continuity --output reports/phase7/bigru-evaluation.json
& $python -m scripts.plot_embedding_v7 --architecture bigru --seeds 44 45 --evaluation reports/phase7/bigru-evaluation.json
& $python -u -m scripts.train_embedding_v7 --architecture transformer-compact --seed 44 --arm control
& $python -u -m scripts.train_embedding_v7 --architecture transformer-compact --seed 44 --arm kd
& $python -u -m scripts.train_embedding_v7 --architecture transformer-compact --seed 45 --arm control
& $python -u -m scripts.train_embedding_v7 --architecture transformer-compact --seed 45 --arm kd
& $python -m scripts.evaluate_embedding_v7 --architecture transformer-compact --seeds 44 45 --continuity --output reports/phase7/compact-evaluation.json
& $python -m scripts.plot_embedding_v7 --architecture transformer-compact --seeds 44 45 --evaluation reports/phase7/compact-evaluation.json
```

Resume an interrupted run with its original architecture, seed and arm. The loader checks the optimizer setup, initialization fingerprint, teacher, cache, data and protocol before restoring the optimizer, RNG and exposure bitmap. For example:

```powershell
& $python -u -m scripts.train_embedding_v7 --architecture bigru --seed 44 --arm kd --resume
```

Completed runs and result files are exclusive. To reproduce a full arm after completion, append `--tag repro1` to its training command and supply the same tag to evaluation and plotting. Choose a fresh evaluation output path. Keep the tag on a resumed reproduction. The sealed pilot and protocol artifacts are reused for a full reproduction.

## Proposed Phase 8 design

If distillation research resumes, first test a single lower alpha or a teacher weighting rule based on agreement with an anchor's authorized known positive and own annotated negative. Pairwise preference, a separate temperature ablation, and averaging rankings from the two full Transformer seeds are later comparisons. The supervised continuation baseline should remain matched and the replacement-development gains should be checked on human-adjudicated document evidence before interpreting the change as transfer.

Use a frozen, human-reviewed document-domain set to compare fixed BM25 L0 against calibrated adaptive candidate routing. Measure whether lightweight dense retrieval recovers evidence missed by lexical search and whether a learned or rule-based gate can avoid unnecessary encoding. Train and calibrate only on authorized development judgments, preserve generation-aware document scoping, and report retrieval, evidence coverage, abstention and CPU latency separately. Phase 8 was not implemented here.
