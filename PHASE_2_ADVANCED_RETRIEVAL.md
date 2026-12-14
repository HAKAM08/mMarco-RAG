# Phase 2 — Advanced retrieval and experimental hybrid RAG

## Executive summary

The production BM25 route now reuses a bounded postings index and preserves the original scores and ordering. The reference run compared the top 100 results for all 300 questions, including returned scores, and found exact parity. The development winner for weighted reciprocal rank fusion tied BM25 on the reference sample. The frozen supplementary check added one top-five success across 1,654 questions. This gain does not justify making hybrid the default.

FastAPI and React expose hybrid as an explicit experiment. BM25 remains the default. The active V3 Control checkpoint, embedding space, ingestion, versioned publication and Atlas contract remain in place. The held-out dataset and live databases were outside the experiment. Git still has no commit, which makes provenance depend on artifact hashes and the preserved workspace.

## Starting architecture and profiling

The original [BM25 scorer](src/document_agent/bm25.py) tokenizes every captured chunk, creates per-document counters and posting lists, recalculates IDF and length normalization, and sorts every row for each query. The Phase 1B reference reports 203.82/265.13 ms median/p95 for BM25 and 114.61/145.64 ms for dense retrieval on preloaded rows. Both methods use generation-aware snapshots, and dense retrieval also checks registered provenance and validates vectors.

A cProfile run over ten evenly spaced reference queries measured 2.932 s cumulative BM25 time. Tokenization accounted for 1.152 s, regex matching for 0.928 s of that time, and counter construction for 0.278 s. The posting append calls accounted for 0.170 s and sorting for 0.033 s. Additional IDF calculations, length handling and posting/scoring loop work were included in the function's own time. This profile used preloaded rows. The benchmark separately times cold build phases, cache lookup, warm scoring and sorting, and snapshot acquisition.

## Lexical cache design

[BM25Index and LexicalCache](src/document_agent/bm25.py) preserve L0 tokenization, k1=1.5, b=0.75, IDF, floating-point term contribution arithmetic and query-term iteration order. The new path saves the original per-term, per-row contribution and scores only matching rows. It preserves chunk ID tie-breaking and the stable input position for duplicate IDs. 

Cache identity encodes the ordered active rows' logical document, generation, chunk ID and text, plus document scope and lexical configuration. Eligible legacy text participates in the fingerprint. Each request reads its eligible snapshot before lookup, so publication or legacy text changes cannot bring stale rows into a subsequent request. A rollback can reuse its earlier index if the ordered snapshot matches. Metadata in the response always comes from the current request's snapshot.

The process-local, locked LRU retains at most eight entries and 32 MiB of estimated posting allocations. The reference index used about 15.0 MiB by this estimate. Indexes store ordinal postings without retaining row text or embeddings. Oversized builds are usable for the request and skipped for retention. Cold construction, in-flight references and Python overhead sit outside the retained estimate. Separate workers independently hash authoritative snapshots. A cold build holds the cache lock, which can delay unrelated warm lookups within that worker. No external cache service is required.

## Measured retrieval latency

| Operation | Median / p95 | Sample size |
|---|---:|---:|
| Original BM25, preloaded snapshot, through rank 100 | 203.77 / 271.39 ms | 300 |
| Warm BM25 with fingerprint lookup, same scope and depth | 26.37 / 28.62 ms | 300 |
| Original BM25 including local versioned JSON snapshot | 441.08 / 594.94 ms | 30 |
| Cached BM25 including local versioned JSON snapshot | 263.67 / 317.31 ms | 30 |
| JSON snapshot acquisition in cached run | 233.67 / 287.18 ms | 30 |
| Warm cache lookup including content fingerprint | 25.69 / 28.04 ms | 30 |
| Selected hybrid, preloaded snapshot with encode and validation | 142.20 / 203.88 ms | 12 |
| Selected hybrid fusion of prepared rankings | 0.117 / 0.163 ms | 300 |

Cold build measured 508.97 ms and the simulated new-generation rebuild measured 510.49 ms, each one observation. The cold index spent 102.70 ms tokenizing, 25.17 ms building counters and mean length, 52.34 ms building postings, and 191.54 ms computing document frequencies and weights. The remainder includes keying and the memory estimate. Warm local scoring and sorting medians were 1.05 and 1.81 ms. L1, L2, L2-accent and L4 direct-index medians/p95 were 2.51/4.00, 2.38/4.02, 2.59/4.03 and 2.70/4.18 ms, respectively, excluding index construction and key lookup.

The run used the same i7-4770HQ, PyTorch CPU build and four Torch threads as Phase 1B. Profile measurements use preloaded chunks, while local end-to-end measurements include the real temporary JSON file read and eligible-row materialization. No HTTP costs are included. Warm preloaded BM25 took about one eighth of the original median. The local JSON request improved by about 40% at the median and is still dominated by parsing. The total experiment peaked at about 516 MiB working set, which includes models and offline evaluation data, while retained postings for one L0 index were estimated at 15.0 MiB.

## French lexical experiments

| Configuration | Behavior |
|---|---|
| L0 | Original casefold and Unicode word regex with internal straight or curly apostrophes. |
| L1 | Retain each token and append the component after a recognized French elision. Each appended term contributes to term frequency, postings and document length, including when the component also occurs independently. Query scoring still counts each unique term once. |
| L2 | NFC and canonical apostrophes, including modifier-letter and left curly forms. Accents are retained. |
| L2-accent | L2 plus optional NFD mark removal. This can merge distinct words and remains a separate experimental condition. |
| L3 | Deferred. No NLTK, Snowball or PyStemmer dependency is installed. A later French Snowball ablation would require authorization to add a package. [Snowball Python package](https://pypi.org/project/snowballstemmer/) |
| L4 | L2 plus the L1 contraction components, measured after the independent variants. |

Tests cover both apostrophe forms, accented and decomposed text, OCR punctuation separators, French singular/plural terms, and technical tokens including Spark SQL, SparkSession, PySpark, MongoDB, FastAPI, and Python 3.11. The existing tokenizer splits version numbers at the dot into separate numeric tokens. The experiments preserve that behavior and retain technical terms as lexical units where L0 does. They do not infer morphological equivalence between singular and plural forms.

| Variant | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Hit@5 | MRR@10 | nDCG@10 | Better / worse at 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L0 | .6400 | .8250 | .8667 | .8867 | .8700 | .7372 | .7734 | — |
| L1 | .6500 | .8183 | .8700 | .9067 | .8733 | .7464 | .7848 | 5 / 4 |
| L2 | .6400 | .8250 | .8667 | .8867 | .8700 | .7372 | .7734 | 0 / 0 |
| L2-accent | .6450 | .8233 | .8633 | .8883 | .8667 | .7417 | .7767 | 0 / 1 |
| L4 | .6500 | .8183 | .8700 | .9067 | .8733 | .7464 | .7848 | 5 / 4 |

L1 was taken to the supplementary check because it tied L4 on the selection metrics and uses just the contraction expansion. L0 remains the production lexical configuration.

## Deep complementarity and fusion methodology

The benchmark uses the Phase 1A seed-42 selection of 300 questions, 2,438 candidate passages and the same annotated positives. V3 vectors are materialized and validated through a temporary LocalStore generation. Float64 matrix products accelerate offline dense ranking on the preloaded compatible corpus. On 12 timed questions, production exhaustive scoring is checked for the same ordering at every depth. Pure L0 and pure dense are sanity controls, and weight extremes reproduce their appropriate rankings.

Recall is the fraction of each question's gold passages retrieved. Hit counts whether at least one was found. The union reports candidate count, separate exclusive gold counts, combined Hit and Recall, and the theoretical Recall@5 from placing as many as five known relevant passages first. That oracle assumes access to the labels. All macros average across questions. RRF itself uses ranks rather than raw scores.

The 48-entry grid was fixed before results were inspected. It combines lexical weights .50/.70/.85/.95 with dense weight 1 minus lexical weight, constants 10/30/60, and equal depths 10/20/50/100. It reuses one ranking per query/method. Recall@5 is the primary selection metric, followed by MRR@10 and nDCG@10, with grid order resolving full ties. The selected configuration is frozen for the other 1,654 validation questions. These questions share the labeled corpus and have prior development exposure, so this is supplementary development evidence. The paired bootstrap uses 2,000 query resamples with seed 42. The selected-grid interval does not account for searching 48 settings.

| K per branch | BM25 recall / hit | Dense recall / hit | BM25-only / dense-only / both / neither | Unique gold L / D | Mean union size | Oracle union hit | Oracle Recall@5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | .8667 / .8700 | .2900 / .2900 | 176 / 2 / 85 / 37 | 177 / 2 | 9.38 | .8767 | .8733 |
| 10 | .8867 / .8900 | .3667 / .3667 | 161 / 4 / 106 / 29 | 162 / 5 | 18.96 | .9033 | .9017 |
| 20 | .9167 / .9167 | .4367 / .4367 | 147 / 3 / 128 / 22 | 149 / 3 | 37.82 | .9267 | .9267 |
| 50 | .9433 / .9433 | .5300 / .5300 | 127 / 3 / 156 / 14 | 129 / 3 | 93.43 | .9533 | .9533 |
| 100 | .9500 / .9500 | .6233 / .6233 | 101 / 3 / 184 / 12 | 103 / 3 | 182.31 | .9600 | .9600 |

The unique gold counts sum exclusive relevant query-passage pairs. Union macro coverage equals oracle Recall@5 in this sample because the observed unions contain at most five relevant passages per question. The JSON records them separately and provides the same tables for the French variants. At depth 100, the .9600 oracle combines .9500 from lexical candidates and 0.0100 additional dense coverage. A deeper pool can help an effective reranker, but most of the measured opportunity is lexical.

The highest Recall@5 among the 48 RRF settings was .8667, and the lowest was .6000. Lexical .95, dense .05 and constant 10 tied completely on the selected metrics at depth 20, 50 and 100. Depth 20 won by grid order and uses the smallest candidate pool of those ties. It matched L0 on Recall@1/3/5/10, Hit@5, MRR@10 and nDCG@10, with 0 improvements and 0 regressions at five across the 300 questions.

The [completed Phase 2 benchmark](reports/phase2/validation_20261203T002753Z_129ccd00.json) contains the complete 48-configuration results, per-query Recall@5 trajectories, each configuration's coverage and fusion-only latency, all lexical-variant depth tables and both controls. The [initial benchmark](reports/phase2/validation_20261203T002456Z_a01170bb.json) records the first grid run before the supplementary lexical and V4 comparisons were added.

| Branch depth | Indexed lexical scoring median / p95 | Exhaustive dense scoring median / p95 |
|---:|---:|---:|
| 5 | 3.27 / 5.27 ms | 88.41 / 91.05 ms |
| 10 | 3.50 / 4.92 ms | 89.52 / 136.94 ms |
| 20 | 3.44 / 4.48 ms | 90.42 / 91.27 ms |
| 50 | 2.99 / 4.25 ms | 77.46 / 90.52 ms |
| 100 | 3.74 / 4.59 ms | 90.13 / 91.10 ms |

These paired 12-query timing samples exclude dense encoding, validation, cache fingerprinting and snapshot acquisition. Both rankers compute scores before truncating, so depth changes the returned list and fusion cost. The small timing samples do not establish a monotonic latency trend.

## Supplementary development check

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Improved / worsened at 5 vs L0 |
|---|---:|---:|---:|---:|---:|---:|
| L0 BM25 | .6375 | .8331 | .8818 | .7225 | .7609 | — |
| Frozen RRF preset | .6375 | .8337 | .8827 | .7227 | .7613 | 1 / 0 |
| L1 French contraction expansion | .6581 | .8646 | .9060 | .7466 | .7853 | 61 / 9 |

The RRF delta was +0.06 percentage points, with a paired percentile interval from 0.00 to +0.18 points. L1 gained +3.14 points, with a paired interval from +2.24 to +4.17 points. The supplementary result supports prioritizing contraction expansion on a separately judged document corpus. This evidence comes from a shared validation collection and does not establish deployment performance.

## Historical V4 reranker comparison

The run reused the historical BM25 top-20 pool and the historical within-pool rank mixture, scored 6,000 V4 pairs in 7.52 s, and kept V4 outside the API.

| Historical pool ordering | Recall@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| Original BM25 | .8667 | .7372 | .7734 |
| Conservative V4 rank contribution, alpha .10 | .8600 | .7398 | .7752 |
| Pure V4 | .5100 | .3269 | .4216 |

The small V4 contribution improved the two supporting rank metrics slightly, while losing Recall@5. This repeats the previous trade-off under the same historical protocol.

## Retrieval architecture and API

```mermaid
flowchart LR
    Q["FastAPI search request"] --> S["Capture document-scoped active snapshot"]
    S --> B["L0 BM25 postings from bounded cache"]
    S --> D["Validate registry, space and vectors"]
    D --> V["V3 exhaustive vector ranking"]
    B --> R["Weighted RRF in opt-in hybrid mode"]
    V --> R
    B --> L["Default BM25 response"]
    R --> F["Passage metadata and optional rank contributions"]
    D -->|Unavailable or no compatible vectors| L
```

The existing dense-local and Atlas routes keep their previous paths. The hybrid route uses one captured active row snapshot for both branches and checks the registry without re-reading visibility. It de-duplicates on document, generation and logical passage ID. Staging, retired and failed generations remain excluded, and legacy or incompatible text can enter only the lexical branch. Lookup uses the fixed experimental preset of lexical .95, dense .05, constant 10 and depth 20 for each candidate list.

`POST /search` accepts `mode: "hybrid"`, existing document scope and optionally `explain: true`. Explanations include each source rank, raw lexical score or dense similarity, each reciprocal-rank contribution and the fusion score. The score expresses ranking strength and has no probability interpretation. If the encoder fails or there are no compatible vectors, the API returns effective `mode: "bm25"`, `requested_mode: "hybrid"` and a fallback reason. React adds an experimental selector entry and displays fallback status. Existing clients can continue using the default request.

## Document-domain evaluation preparation

No reviewed document-domain dataset is available. The [question schema](docs/document_domain_question.schema.json), [annotation sheet](docs/document_domain_annotation_template.csv) and [synthetic fixtures](tests/fixtures/document_domain_synthetic.json) are preparation artifacts. The synthetic questions are marked synthetic and are used for page-preservation and retrieval checks.

Build an authorized corpus with four strata covering university course PDFs, technical documentation, scanned documents and OCR screenshots. Record each source hash, extraction method, page numbering, and generation. Draft around 140 questions, stratified across exact terms, French paraphrase, numeric reasoning, multiple passages, multiple documents, and no-support cases. Keep a fixed mixture across OCR/native strata and freeze the question sample before comparing methods.

Use two independent reviewers to mark answerability and quote supporting page spans. Record repeated evidence rows by question ID and use evidence groups to distinguish interchangeable passages from evidence that must be combined. Adjudicate conflicting labels, retain initial judgments, verify page spans against originals, then link stable passage and generation IDs where available. Keep draft and synthetic items outside reported human evaluation. Evaluate passage Recall, distinct evidence-group coverage, page-level accuracy, OCR versus native performance and behavior on unsupported questions. Report sample sizes, annotation agreement and versioned corpus/query fingerprints.

## Reproduction

Run from the repository root in PowerShell:

```powershell
$env:PYTHONHASHSEED = '42'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe scripts/benchmark_retrieval_phase2.py --with-v4
Remove-Item Env:PFA_PHASE1C_MONGO -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest -q -rs -p no:cacheprovider
Push-Location frontend
npm.cmd run test
npm.cmd run typecheck
npm.cmd run lint
Pop-Location
```

The runner writes a new timestamp-and-UUID artifact with corpus and query identities, manifest, execution status, options, hardware and software details, timings, outcomes and fixed-seed intervals. Its inputs are local validation data and checkpoints. To exercise the UI locally, set `AGENT_BACKEND=local` before starting the existing API and frontend. A versioned local fixture or locally indexed documents can supply compatible vectors.

## Automated verification

| Check | Phase 1C | Phase 2 |
|---|---:|---:|
| Backend | 62 passed, 6 skipped | 69 passed, 6 skipped |
| Frontend | 4 passed | 5 passed |
| TypeScript and ESLint | Passed | Passed |

The new tests cover exact L0 scores, LRU eviction and size limits, scope, legacy changes, active visibility across a concurrent replacement, rollback, French token behavior, RRF contributions and ties, multiple gold passages, explicit fallback, and synthetic PDF evidence. The first run exposed an incorrect eviction expectation in the new test because it had refreshed the original entry. The corrected test refreshes the scoped entry before inserting a new one. The application and existing test assertions were unchanged by that correction.

## Files

- Retrieval and API changes in `src/document_agent/bm25.py`, `src/document_agent/hybrid.py`, `src/document_agent/store.py`, and `src/document_agent/api.py`.
- Frontend changes in `frontend/src/api.ts`, `frontend/src/pages/research.tsx`, and `frontend/src/workspace.test.tsx`.
- Offline experiment and tests in `scripts/benchmark_retrieval_phase2.py` and `tests/test_advanced_retrieval.py`.
- Schema, annotation template and synthetic fixtures linked above. This report and the JSON benchmark runs under `reports/phase2/` are new.

## Limits and Phase 3 recommendation

Real MongoDB storage and live Atlas readiness remain deployment gates. Timings use one CPU and a synthetic local snapshot, and full JSON parsing dominates the warm local request. Cache hit rate depends on scope and replacement frequency. The benchmark does not estimate HTTP tail latency, multi-worker memory or ANN costs. Sparse qrels can miss real evidence, and 113 validation passages exceed the encoder's token cap. No model training or held-out test evaluation was performed.

Phase 3 should first collect and adjudicate the document-domain benchmark, then measure page-level retrieval and cost on that corpus before considering adaptive routing. Keep BM25 as the production baseline and treat hybrid as a comparison arm. Pursue isolated MongoDB and disposable Atlas verification before database-dependent deployment. LLM integration is outside this phase.
