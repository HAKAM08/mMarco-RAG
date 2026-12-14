# Phase 1A — Reproducible application-aligned retrieval baseline

## Executive summary

All six historical headline scores reproduced, and all 24 originally reported metric values matched at published precision. Production BM25 reached **86.67% Recall@5** and the active V3 Control encoder reached **29.00%** on the same validation pool. V3 Mined reached **29.33%**, while Control led the dense checkpoints on Recall@1, MRR@10 and nDCG@10. Keep Control as the serving dense reference and BM25 as the default retriever.

Dense retrieval recovered two BM25 misses in 300 questions. An oracle choice between the top-five results would raise Hit@5 from **87.00% to 87.67%**. The gain is small even with knowledge of the labels. The benchmark supports further targeted development analysis and provides little evidence for broad hybrid deployment on this corpus.

The measured run is [validation_20261202T232834Z_7d9b61e0.json](reports/phase1a/validation_20261202T232834Z_7d9b61e0.json). It records completed status and all metrics, identities, timings and sampled ranking evidence. Production code and historical artifacts were preserved.

## Benchmark methodology

The benchmark has two protocols over identical validation queries, passages and judgments. **Historical reproduction** invokes the existing historical BM25 matrix, dense encoding and V4 reranking helpers, without calling their report-writing entry points. **Application-aligned** invokes the production `rank_bm25`, `rank_vectors`, and `CustomEmbedder.encode` functions against an in-memory fixture. It resolves the active encoder through FastAPI's existing `get_embedder` factory. Dense vectors are generated once per model for the application protocol and reused across queries within that run. The historical protocol performs its own batched encoding and matrix dot products to preserve its numerical path.

The fixture treats each unique mMARCO passage text as one indexed chunk and preserves its full text. The harness measures retrieval service behavior on pre-segmented passages. It leaves PDF/OCR extraction, page chunking, transport, persistent storage and Atlas outside this benchmark so that those steps cannot change the shared relevance judgments. Production vectors use per-query encoding and Python dot products over stored lists. Historical vectors use batched query encoding and a float32 matrix multiply. Production BM25 rebuilds its lexical index for each query and discards nonpositive scores. Historical BM25 builds an inverted index once per matrix and can rank zero scores. It uses `lower()` and float32 precomputed weights, while production uses `casefold()` and Python floating-point arithmetic. Both use k1=1.5 and b=0.75. Historical ties preserve sorted corpus order. The benchmark assigns zero-padded ordinal chunk IDs in that same order so production's ID tie-break agrees for exact score ties.

V4 pairs the query with each passage in **historical BM25's top 20** and sorts the pool by the neural logit, preserving BM25 order for tied logits. It uses the saved checkpoint's 48-query and 192-total-token caps and reuses `[UNK]` as the separator. The reported pipeline gets its candidate coverage from BM25. The alpha-zero sanity check recovered historical BM25, and alpha one reproduces the documented neural-only ordering within that pool. Full-corpus joint scoring is outside this protocol.

### Metric definitions

For each query, let \(G\) contain its annotated relevant passage IDs. An unjudged passage contributes zero relevance in this calculation. The reported metric is the unweighted mean across queries.

| Metric | Per-query calculation |
|---|---|
| Recall@1/3/5/10 | Number of members of \(G\) among the first \(K\) returned passages divided by \(|G|\). Missing ranks make no contribution. |
| MRR@10 | Inverse rank of the first annotated relevant passage within ten, or zero if absent. |
| nDCG@10 | Sum of \(1/\log_2(r+1)\) at relevant ranks \(r \leq 10\), divided by the same sum for an ideal ranking with up to ten gold passages. Relevance is binary. |
| Hit@5 | One if at least one annotated relevant passage appears in the first five, zero otherwise. |

For single-positive queries, Recall@5 and Hit@5 have the same per-query value. The default sample has three multi-positive queries, so the two aggregate measures can differ. Rankings shorter than ten remain short, and duplicate ranked IDs raise an error. The harness checks the four original metrics against the historical metric helper. It reports four decimal places as fractions. Latency is measured separately and never used to rank candidates.

## Dataset and candidate corpus

The validation input is the local mMARCO-French V2 split. The harness has a fixed validation path and no split option. It groups by exact query text and deduplicates exact passage strings. The candidate corpus is the union of all positive and explicit negative texts from the full validation split. It remains constant when fewer queries are sampled. Relevance consists of all recorded positive passages for the exact query. A row's negative is a candidate, and the rest of the corpus also supplies competing passages. They are generally unjudged for that query. V3 mined candidates are training data and are not added to this evaluation corpus.

The default protocol samples 300 sorted query strings without replacement using seed 42 and sorts the chosen strings before scoring. The result file fingerprints the exact validation bytes, ordered corpus, ordered query sample and query-to-passage judgments. These detect changes in the corpus or protocol despite the unborn Git branch. Ordinal passage IDs are scoped to the ordered corpus fingerprint. They carry no upstream document or page ID.

| Validation inventory | Count |
|---|---:|
| Triplet rows | 2,000 |
| Unique exact queries | 1,954 |
| Additional occurrences of repeated query strings | 46 |
| Unique candidate passages | 2,438 |
| Unique positive / negative field texts | 1,962 / 477 |
| Texts appearing in both corpus roles | 1 |
| Additional occurrences of repeated passage strings | 1,562 |
| Duplicate exact triplets / same-query exact label conflicts | 0 / 0 |
| Multi-positive queries, full / sampled | 10 / 3 |
| Candidate passages exceeding active 192-token cap | 113 |

NFC, whitespace and casefold normalization did not reduce either unique count. Phase 0 verified zero normalized exact train/validation query or passage overlap. The validation file SHA-256 is `9e4548797ccba38eee2d6a80965b2f9edff98be0590fd8a72991a79fa99d1991`. The ordered corpus SHA-256 is `a5103baad1395bbc2a594b10f8faa009b24e5e5db60e76646fe0e7ed8a92ba53`.

## Active checkpoint and experiment identities

| Property | Active serving value |
|---|---|
| Checkpoint | `checkpoints/v3/control_best.pt` |
| Checkpoint SHA-256 | `4392d79c9f93997313bc5c3a7f17a6492f5be41dfc106f2981a18caf8372182a` |
| Tokenizer | `models/v2/tokenizer.json` |
| Tokenizer SHA-256 | `613bbaef4682ee7a6c25e90953ee6dddb260694bc3a932b333625f2388ecc2bd` |
| Architecture | `BiGRUEncoderV2` with 8,000 × 64 embeddings, one bidirectional GRU with hidden width 64 per direction, length-masked mean and 128D projection. 578,432 trainable parameters. Dropout 0.2 during training and eval mode for inference. |
| Sequence | Maximum 192 IDs. NFC byte-level BPE, case preserved, no prefix space, no added special tokens, PAD 0, UNK 1, prefix truncation, right padding to batch maximum, and UNK fallback for an empty token sequence. |
| Similarity | L2-normalized 128D vectors. Exhaustive local search uses a dot product. The configured Atlas index definition uses cosine. |

`src/document_agent/embedding.py:17` explicitly defaults to Control and `src/document_agent/api.py:57–60` checks that checkpoint for health. V4 also names it as its source in `scripts/train_reranker_v4.py:33`. This establishes deliberate wiring. This checkout contains no decision record or commit history explaining its selection. The validation rank metrics give a plausible reason to favor Control as a dense reference, with the tradeoff reported below.

The historical paths came from the existing evaluators and were checked against checkpoint metadata. V2 stores selected epoch 4. Extended stores the V2 source and cumulative best epoch 8. `encoder_v2_extended_final.pt` and its `best_encoder.pt` alias have identical bytes (SHA-256 `79f23981ccaf4fd3eb6f4ef366dd2a1ed51e395743820c82561879ff0e6e85d2`). V3 Control and Mined both identify the extension as their source, record the variant and select epoch 2. The Control checkpoint records zero mined candidates and Mined records 15,626. They record the same digest for the training container, which the trainer uses for both variants after checking that its triplets match V2 train. The V4 metadata identifies V3 Control as its source and records epoch 2, the pair limits and annotated-triplet training. V1, smoke checkpoints and cross-encoder weights were excluded from application dense comparisons because they use a different tokenizer/model interface or are intermediate diagnostics.

## Historical versus reproduced results

| Method | Historical Recall@5 | Reproduced R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Hit@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 86.67% | 64.00% | 82.50% | 86.67% | 88.67% | .7372 | .7734 | 87.00% |
| BiGRU V2 | 25.33% | 11.33% | 22.83% | 25.33% | 32.00% | .1786 | .2126 | 25.33% |
| BiGRU V2 Extended | 27.50% | 14.00% | 24.67% | 27.50% | 36.33% | .2040 | .2417 | 27.67% |
| BiGRU V3 Control (active checkpoint) | 29.00% | 15.00% | 25.33% | 29.00% | 36.67% | .2121 | .2488 | 29.00% |
| BiGRU V3 Mined | 29.33% | 13.67% | 25.00% | 29.33% | 36.67% | .2058 | .2440 | 29.33% |
| BM25 top-20 → V4 neural rerank | 51.00% | 17.33% | 38.67% | 51.00% | 72.83% | .3269 | .4216 | 51.33% |

The original reports record Recall@1/5, MRR@10 and nDCG@10. The structured run records zero difference for all four metrics per method. R@3, R@10 and Hit@5 in the table are computed in the new run. Historical BM25 candidate retrieval achieved **91.67% Recall@20 and Hit@20**, with **91.67% oracle Recall@5** when placing all available gold passages as high as possible. V4 scored 6,000 pairs and attained **51.00% Recall@5** within that same pool. There is no full-corpus V4 metric.

## Application-aligned results

| Production method | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Hit@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 64.00% | 82.50% | 86.67% | 88.67% | .7372 | .7734 | 87.00% |
| Exhaustive V2 | 11.33% | 22.83% | 25.33% | 32.00% | .1786 | .2126 | 25.33% |
| Exhaustive V2 Extended | 14.00% | 24.67% | 27.50% | 36.33% | .2040 | .2417 | 27.67% |
| Exhaustive V3 Control | 15.00% | 25.33% | 29.00% | 36.67% | .2121 | .2488 | 29.00% |
| Exhaustive V3 Mined | 13.67% | 25.00% | 29.33% | 36.67% | .2058 | .2440 | 29.33% |

All four dense methods had identical ordered historical and production top tens for all 300 queries. This rules out a ranking difference from batch shape or dot-product implementation on this specific fixture. Production BM25 differed for one query, `casting d'enterrer l'ex`, in which it returned three positive-score passages. Historical BM25 filled the remaining ranks with zero-score candidates. The gold passage was returned in both. Aggregate metrics matched. Taken together, these comparisons attribute the dense model quality differences on this fixture to the checkpoints under the common text and tokenization protocol. Any effects of production PDF segmentation, OCR and Atlas remain outside this attribution.

V3 Mined returned one additional annotated success at five overall. Control returned more at one and three, had the best MRR and nDCG among the bi-encoders, and tied at ten. These are validation differences from one seed and sample. Keep the already deployed V3 Control checkpoint as the dense reference and retain Mined as the alternative if a future, predefined deep-recall objective warrants it. V4 is a distinct, candidate-limited pair scorer and cannot replace the serving embedder.

## Latency and resource consumption

| Production method | Query encode median / p95 (ms) | Rank median / p95 (ms) | End-to-end median / p95 (ms) | In-memory indexing (s) | Passage embeddings/s |
|---|---:|---:|---:|---:|---:|
| BM25 | — | 204.04 / 257.59 | 204.04 / 257.59 | Rebuilt per query | — |
| V2 | 2.41 / 4.09 | 93.25 / 136.03 | 96.07 / 139.05 | 3.138 | 777.6 |
| V2 Extended | 2.37 / 4.09 | 90.95 / 112.79 | 93.36 / 114.67 | 3.103 | 786.0 |
| V3 Control | 2.19 / 4.24 | 92.51 / 117.53 | 94.91 / 121.04 | 3.504 | 696.6 |
| V3 Mined | 2.44 / 4.03 | 92.11 / 116.80 | 94.91 / 120.00 | 3.064 | 797.1 |

Measured on Windows 10 with an Intel Core i7-4770HQ at 2.20 GHz, eight logical CPUs, four Torch threads, Python 3.11.9, Torch 2.15.0+cpu, NumPy 2.4.6 and tokenizers 0.23.3. Each method had ten warm-up invocations excluded from the timing distribution and 300 serial measured queries on 2,438 candidates. The same first ten queries then appear in the measured sample. Production batch sizes were 32 for embedding the corpus and one for encoding each query. Historical dense batch size was 48 and V4's was 32. Wall-clock intervals use `perf_counter` and an interpolated percentile. End-to-end timing runs from service entry through ranked results. It excludes HTTP, result rendering, database and file I/O, and initial model load. Indexing times include encoding and attaching the vectors to in-memory rows. Throughput uses encoding duration, including converting tensors to lists. All dense runs had maximum vector norm error about (1.19 	imes 10^{-7}).

The entire benchmark process peaked at **458.22 MiB** Windows working set, including both protocols, libraries and result buffers. This is a process high-water mark, not a per-method allocation or application capacity estimate. Full run elapsed time was about 222 seconds. BM25's measured rank cost includes rebuilding its postings per query. These timings reflect this single run and are not performance guarantees.

## Complementarity and oracle upper bound

| Top-five annotated hit category | Queries |
|---|---:|
| BM25 only | 176 |
| V3 Control only | 2 |
| Both | 85 |
| Neither | 37 |

BM25 hit 261 questions and Control hit 87. The oracle union hits **263/300**, or **87.67%**, by assuming a perfect chooser if either top-five list has a gold passage. On macro Recall@5, the oracle that can select up to five gold IDs from either list reaches **87.33%**, versus BM25's **86.67%**. Neither figure represents achieved hybrid retrieval. The two dense rescues show some complementarity. The ceiling gain of about 0.67 percentage points and 176 BM25-only successes make a general combination a weak hypothesis here. Test any future selective route on independent document-domain development judgments with paired uncertainty and latency costs.

## Error analysis

The structured artifact preserves eight deterministic examples, two per category, with original questions, full annotated passages, both top-five lists, ranks and raw scores, document frequencies, query BPE segments and each cited passage's raw token count. The table highlights representative entries. Scores describe order within a single method.

| Case | Gold and measured outcomes | Observation and possible explanation |
|---|---|---|
| BM25 only. “Cortana peut-il transférer des messages sms au PC” | Gold `p00000453` discusses Cortana and Windows PC SMS, at BM25 rank 2 (27.0375). BM25 rank 1 is about iPhone SMS (34.5135). Dense rank 1 is about epithelial tissue (0.5973). | `cortana` appears in only two candidates and carries distinctive lexical evidence. BPE splits “Cortana” into three pieces and lowercase “sms” into three. That segmentation is observable. Its effect on the dense rank is untested. |
| BM25 only. “Est-ce que les symptômes de Lyme vont et viennent” | Gold `p00001511` repeats the phrase and is BM25 rank 1 (34.0663). Dense rank 1 is about influenza (0.5465) and rank 2 concerns Lyme treatment (0.5392). | Exact phrase terms support lexical retrieval. Disease-related passages can be close in topic while missing the requested symptom pattern. |
| Neural only. “combien de temps faut-il s'échauffer” | Gold `p00000403` gives a warm-up duration and is dense rank 3 (0.4542). BM25 rank 1 is about immigration wait times (22.1060). | The query's `s'échauffer` token has zero document frequency. Gold uses `d'échauffement` and `vous échauffer`, with a numeric answer absent from the query. The match is consistent with some generalization across French forms. |
| Neural only. “qu'est-ce que l'étaiement en termes d'excavation” | Gold `p00002425` defines excavation shoring, dense rank 3 (0.5391). BM25 rank 1 is an engineering FAQ (13.4608). | The lexical regex keeps `l'étaiement` and `d'excavation` as single tokens. Gold uses `Étaiement`, `d'étaiement` and `d'une excavation`. Shared instructional wording favors generic definition pages. |
| Both. “Où est né John Quincy Adams” | Gold `p00000863` names Braintree, at BM25 rank 1 (36.0348) and dense rank 2 (0.6260). BM25 rank 2 mentions John Adams. Dense rank 1 is about a game release date (0.6395). | Exact names distinguish nearby people. Both gold and the dense distractor contain dates. Any role of numerical or date cues in the dense rank is a hypothesis. |
| Neither. “ce qui rend. mes pieds gonflent” | Gold `p00000923` discusses fluid causing feet and ankles to swell. BM25 rank 1 is a migraine forum post (12.0008). Dense rank 1 is about allergic swelling (0.4699). | The malformed query and `gonflent` versus `gonfler` / `enflure` variation reduce exact overlap. Dense ranks a topically related passage about a different body location. |
| Neither. “combien de temps attendre après un bronchodilatateur avec spirométrie” | Gold `p00002075` describes a reversibility test. BM25 rank 1 is about waiting to apply for jobs (15.8642), while dense rank 1 is about blanching vegetables (0.5549). | The singular `bronchodilatateur` has zero document frequency and gold has the plural. Both rankers can retrieve passages with similar timing wording and unrelated subject matter. |

The highlighted gold passages fit within 192 tokens. Truncation cannot explain those individual gold omissions. It remains an open issue for 113 of the corpus candidates, and the fixture does not label answer span position. Model behavior on names, quantities, or any specific French construction cannot be inferred from this small qualitative sample. Similar passages that lack an annotation can still be relevant, so the report uses the observed content and recorded qrels instead of treating every unjudged result as a proven negative.

## Evaluation limitations

- Validation is a sampled development benchmark drawn from the source's training distribution. Its incomplete positive judgments and lack of upstream document IDs limit transfer to a document corpus. Exact string deduplication cannot catch paraphrases or other near duplicates. The independent held-out file was never opened, inspected, transformed or scored.
- Historical V4 scores search within the lexical pool. Its candidate ceiling depends on the documented pool size. The historical helper uses sentinel scores outside the pool and a common metric routine with depth ten. A pool smaller than ten could admit sentinel positions into rank-sensitive metrics. This run fixes the historical pool at 20.
- The two protocols share candidates and judgments. The production fixture preserves the benchmark's passage boundaries and skips PDF/OCR, Atlas approximation, disk I/O, transport and concurrent load. It does not evaluate document extraction, quote grounding or page-link precision. The 192-token cap can exclude passage tails from dense scoring while BM25 uses the full text.
- Python's fixed hash seed stabilizes the existing set iteration used to accumulate BM25 contributions. Floating-point libraries and batch shapes can still produce near-tie differences across machines. Ordinal fixture IDs intentionally align exact tie order; deployed content-hash IDs can resolve ties differently. No checkpoint was chosen or tuned using the held-out file.

## Embedding compatibility contract for Phase 1B

Use a versioned canonical manifest with an `embedding_space_id` derived from its semantic fields.

| Manifest domain | Required fields |
|---|---|
| Encoder | Architecture identifier and implementation version, weight SHA-256, vector dimensions and numeric representation. |
| Tokenizer | Artifact SHA-256, vocabulary and special-token IDs. |
| Text processing | Versioned normalization, casing, special-token insertion, empty-input handling, truncation direction, max length, padding, pooling and vector normalization. Track extraction and chunking versions separately as corpus provenance. |
| Search | Similarity and expected norm, vector field, dimension, index definition version and embedding space indexed. |
| Generation | UTC generation timestamp, source hash, document and generation IDs, expected chunk count and metadata schema version. The timestamp is for traceability. It does not change the embedding space ID. |

Bind each query to the active manifest and check its space ID, shape, finite values and norm before retrieval. Local vector retrieval should only scan rows from the matching embedding space and active document generations. Atlas should query a matching index or versioned collection and validate its dimension, field, similarity, filtering support and readiness before enabling it. Unknown provenance stays unknown and should be excluded from dense results until the source is verified and the vectors rebuilt. Dimension 128 alone establishes shape compatibility. It cannot show that two checkpoints encode comparable coordinates.

For a model or preprocessing change, build a new vector space using retained text or authorized sources, in a separate generation or shadow collection. Validate chunk coverage, finite vectors, representative ranking and index readiness. Switch the query encoder and index binding together using a versioned routing record. Keep the previous binding available long enough to roll back, and remove it after the rollback window and any in-flight reads have expired.

## Proposed safe document replacement

Allocate an immutable generation ID for each replacement. Stage chunks under a unique key containing document ID, generation ID and chunk ordinal. Store the content hash and manifest, write staged chunks idempotently, and verify the full expected chunk set and vector provenance. Keep staging rows out of normal retrieval. For Atlas, verify staged content is queryable in the intended index before publication and explicitly account for index propagation.

Publish by atomically comparing and swapping a document catalog pointer from the expected active generation to the validated generation. Use a version or revision check to prevent concurrent uploads from publishing over each other. Ensure search resolves a consistent active-generation view, including vector results. For Atlas, design the supported eligibility filter or a shadow-index cutover and verify its propagation semantics. Post-filtering stale ANN hits alone can reduce coverage and needs a defined fallback and measurement. Retain the old generation until activation is verified and the rollback window has passed. Clean failed staging rows asynchronously, with a retention policy and protection for the active generation. In JSON mode, use coordinated writes with a version check and atomic publication so two writers cannot silently lose updates.

## Remaining issues and Phase 1B

Phase 1B should implement manifest persistence and compatibility checks, safe document generation activation, and explicit index administration and readiness. Verify retry idempotency, partial-write behavior, concurrent updates and stale-generation filtering in isolated tests before any live migration. Keep the current BM25 and encoder defaults during that work. Use Phase 1A artifacts for retrieval regression checks. An independently judged document-domain development corpus is still needed to establish OCR and chunking relevance, assess Atlas approximate retrieval and test whether lexical and dense complementarity transfers.

## Exact reproduction command

From the repository root in PowerShell, using the existing virtual environment and the default application checkpoint configuration:

```powershell
$env:PYTHONHASHSEED = '42'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe scripts/benchmark_retrieval_phase1a.py --seed 42 --max-queries 300 --threads 4 --batch-size 32 --historical-batch-size 48 --reranker-batch-size 32 --warmup 10
```

Every execution writes a uniquely named JSON file under `reports/phase1a/` unless `--output-dir` sets a different destination. Output files are opened exclusively. Results include execution status, timestamps, quality and timing, software and hardware, model identity and checkpoint metadata, query and corpus hashes, rank-change counts, and error examples with original text and raw scores. The per-model vector cache key binds the compatibility ID, ordered corpus and batch size. The vector rows live in memory for one execution. Git had no commits, so the JSON records a null commit. The snapshot, exact inputs and installed versions should be retained together.

## Automated verification and files

| Check | Phase 0 | Phase 1A |
|---|---:|---:|
| Python pytest | 28 passed | 34 passed in 9.09 s |
| React Vitest | 4 passed | 4 passed in 3.57 s |
| Frontend TypeScript check | Passed | Passed |
| Frontend ESLint | Passed | Passed |

The new six tests cover hand-calculated metrics and cutoffs, ties and empty production results, corpus/qrels consistency, exclusive UTF-8 result serialization and compatibility key changes. The first sandboxed Vitest invocation hit an esbuild path permission error. The suite passed under the existing escalated test command. It emitted the same non-failing Node localStorage warning as Phase 0.

Only four files were created: the benchmark CLI at `scripts/benchmark_retrieval_phase1a.py`, focused tests at `tests/test_benchmark_retrieval_phase1a.py`, this report, and the run JSON under `reports/phase1a/`. The workspace was already untracked on an unborn Git branch at the start. No commit, dependency change, production edit, model training, dataset transformation or live MongoDB operation was performed. The benchmark accessed validation only. Phase 1B remains future work.
