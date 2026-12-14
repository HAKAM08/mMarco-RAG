# Phase 0 — Technical audit of the PFA document research agent

## 1. Executive summary

The checkout implements a document ingestion and passage retrieval application. A French React workspace calls FastAPI. The backend extracts text from native PDFs or uses an optional Indra OCR adapter, embeds page-bounded chunks with a custom BiGRU, and stores them in local JSON or MongoDB. Search exposes BM25, an exhaustive local vector scorer, and an Atlas vector query. Hybrid fusion and the V4 reranker exist as offline experiments. LLM generation is missing.

The configured backend is MongoDB. The effective checkpoint in this environment is the default `checkpoints/v3/control_best.pt`, a 578,432-parameter CPU encoder that produces 128-dimensional normalized embeddings with a 192-token input cap. A real-model PDF upload and both local search modes worked with an in-memory store. A real offline Indra preview worked on one synthetic image. Atlas deployment remains unverified.

All six historical Recall@5 figures are present in validation artifacts. The audit reproduced BM25 and the BM25 candidate-pool results in memory. The neural numbers below are recorded validation results. The highest observed retrieval score among the reported learned configurations remains well below BM25 on this benchmark. Retain BM25 as the baseline while establishing a reproducible, application-aligned evaluation and hardening storage and provenance.

Status terms used throughout are **implemented**, **partially implemented**, **missing**, and **unverified**. Severity reflects impact on data integrity, deployment, or scientific conclusions. Evidence references are relative to the repository root.

## 2. Actual repository structure

| Area | Purpose and present contents |
|---|---|
| `src/document_agent/` | `api.py` defines the core FastAPI app, configuration, dependency factories and routes. `api_indra.py` registers the OCR routes on that same app. `pdf_ingest.py` extracts native text and provides shared filename and chunking helpers. `ocr_ingest.py` validates files and adapts Indra. `embedding.py` loads the serving encoder and batches inference. `bm25.py` implements the two exhaustive search modes. `store.py` implements JSON storage and MongoDB CRUD/query operations. |
| `src/model/`, `src/training/` | `encoder.py` and `train.py` are the legacy word-level model and trainer. `encoder_v2.py` and `train_v2.py` define the current encoder family and original contrastive trainer. `reranker_v4.py` defines joint pair encoding, padding and scoring. Package initializers have no orchestration role. |
| `scripts/` | Collection and preparation: `inspect_mmarco.py`, `prepare_mmarco.py`, `fix_validation.py`, `rebuild_mmarco_splits.py`, `check_data.py` are legacy tools. `collect_mmarco_v2.py` and `prepare_mmarco_v2.py` collect and group-split the larger sample. `train_tokenizer_v2.py` and `check_token_lengths_v2.py` train and inspect BPE. |
| `scripts/` continued | Experiments: `continue_v2_training.py`, `train_v3_experiment.py`, `train_reranker_v4.py` train later stages. `mine_hard_negatives_v3.py` creates candidates and `export_mined_review_v3.py` exports manual review material. `audit_relevance_v2.py`, `evaluate_retrieval.py`, `diagnose_retrieval.py`, `evaluate_retrieval_v2.py`, `compare_v2_checkpoints.py`, `compare_v3_experiment.py`, `analyze_complementarity_v2.py`, `check_bm25_reranker_v4.py`, and `evaluate_reranker_v4.py` analyze labels, compare runs, or evaluate retrieval and reranking. `create_atlas_vector_index.py` is a standalone administrative script. |
| `models/v2/`, `checkpoints/` | Serialized BPE and tokenizer statistics. Fourteen local Torch checkpoints span legacy, V2, extension, V3 control/mined and V4, including smoke artifacts. |
| `data/`, `reports/` | Local raw and prepared triplets, legacy grouped split and backup, V2 split metadata, and V3 mined and smoke data. Reports contain V2 retrieval and fusion metrics, V2 extension comparison, V3 retrieval/mining summaries and manual review exports, and V4 pool and rerank metrics. The local application JSON store path is defined in code and was absent. |
| `frontend/` | Vite entry point and proxy, React app shell/context, typed fetch client, styles and shared UI. `pages/` contains dashboard, research, library, OCR and system status. `workspace.test.tsx` covers mocked API interactions. Package manifest, lockfile, TypeScript and ESLint configurations are present. |
| `tests/`, root documentation | Pytest covers V1/V2 encoders, V3 mining and objective, V4 pair model and rank mixing, native PDF, local storage and retrieval, OCR adapters and HTTP contracts. `README_FRONTEND.md` documents the workspace and proxy. `README_INDRA_OCR.md` documents the OCR add-on and its first-use weight dependency. `configs/`, `docs/` and `notebooks/` contained no regular files. |
| Git and ignored artifacts | `master` is unborn with an empty tracked index, no refs or reflog history, and untracked source, docs and reports. There is no commit history to establish when features or results changed. `.gitignore:1–17` excludes environment files, caches, raw/processed data and checkpoint files. Frontend dependency and build directories are also ignored. Existing dependencies and generated caches were excluded from inventory traversal except for targeted package verification. |

## 3. Current technology stack

| Layer | Observed environment or declaration |
|---|---|
| Python and ML | Python 3.11.9, PyTorch 2.15.0+cpu, tokenizers 0.23.3, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, datasets 5.2.0 and huggingface-hub 2.4.0. Training and serving use PyTorch, with sparse CPU lexical mining in SciPy/scikit-learn. |
| HTTP and data | FastAPI 0.165.0, Pydantic 2.14.3, Starlette 1.10.0, Uvicorn 0.54.0, PyMongo 4.20.0, python-dotenv 1.2.4, python-multipart 0.0.34 and HTTPX 0.28.1. |
| Documents | PyMuPDF 1.28.2, Indra OCR 1.2.0, ONNX Runtime 1.32.0 and Pillow 12.3.0. Indra uses external OCR weights. The embedding and reranking models use project-trained weights. |
| UI and tests | Node 26.14.0, React 19, React Router 7, TypeScript 5.8, Vite 7, Tailwind 4 and Vitest 3.2.7. Backend uses pytest 9.2.0. |
| Reproduction | `requirements_document_agent.txt:1–8` declares ranges and assumes Torch and tokenizers are preinstalled. `requirements_indra_ocr.txt:1–3` pins Indra and ranges Pillow. Python training and evaluation dependencies have no complete locked manifest. `frontend/package-lock.json` locks the JavaScript dependency tree. |

## 4. Actual architecture

```mermaid
flowchart LR
    UI["React workspace"] --> Proxy["Vite same-origin API proxy"]
    Proxy --> API["FastAPI core app"]
    API --> PDF["Native PDF text extraction"]
    API --> OCR["OCR routes with api_indra entry point"]
    OCR --> Indra["Indra OCR"]
    Indra --> Preview["Page text preview"]
    Indra --> Chunk["Page-bounded word chunks"]
    PDF --> Chunk
    Chunk --> Enc["Custom BPE and V3 Control BiGRU"]
    Enc --> Store{"Configured chunk store"}
    Store --> JSON["Local JSON"]
    Store --> Mongo["MongoDB chunks"]
    API --> Search{"Search mode"}
    Search --> BM["BM25 over all stored chunks"]
    Search --> Vec["Encode query and scan stored vectors"]
    Search --> Atlas["Encode query and call Atlas vector index"]
    Mongo --> Atlas
    BM --> Results["Ranked snippets with filename and page"]
    Vec --> Results
    Atlas --> Results
    Results --> UI
    subgraph Offline["Offline experiment scripts"]
      Bench["mMARCO validation benchmark"] --> RRF["Weighted RRF"]
      Bench --> Rerank["V4 reranking and rank mixtures"]
    end
```

The Atlas route and index definition are implemented. Live Atlas behavior is unverified. The offline branch has no runtime connection to the API. `api_indra.py:16–18` contains an optional import for an earlier answer add-on absent from this checkout.

## 5. Document ingestion pipeline

1. The library chooses native PDF upload or OCR upload. The OCR Studio can first submit a preview and resubmits the original file for indexing. The Vite proxy strips `/api` and forwards to loopback port 8001. See `frontend/src/api.ts:49–94`, `frontend/src/pages/library.tsx`, `frontend/src/pages/ocr.tsx`, and `frontend/vite.config.ts:5–16`.
2. The native API bounds the multipart file read at 12 MiB plus one byte and checks the filename. PyMuPDF checks the signature, rejects password protection and documents over 150 pages, and extracts sorted text by page. It normalizes whitespace and skips pages without text. A text-free PDF returns an error directing the caller to OCR. Mixed PDFs uploaded through the native route can silently omit scan-only pages. See `api.py:71–93` and `pdf_ingest.py:38–72` under `src/document_agent/`.
3. OCR validates the payload before its cached Indra converter runs in a threadpool. The adapter writes upload bytes to an isolated temporary directory, flattens OCR whitespace and converts page indices to 1-based values. OCR preview returns text for up to five pages, 2,000 characters per page. OCR indexing shares the chunker and adds source type, extraction method and OCR source. See `src/document_agent/api_indra.py:21–70` and `src/document_agent/ocr_ingest.py:74–122`.
4. Both ingestion modes create up to 200-word chunks with 40-word overlap and a 160-word stride, separately on each page. SHA-256 of the original bytes is the document ID. The chunk ID combines that hash, physical page number and zero-based chunk index. The server sanitizes filenames. Byte-identical reuploads target the same document even when renamed or processed via the other extraction route. Byte-different copies and near-duplicate passages can coexist. See `src/document_agent/pdf_ingest.py:12–35,47–65` and `src/document_agent/ocr_ingest.py:99–117`.
5. The embedder applies the repository tokenizer to each chunk, keeps the first 192 IDs, uses UNK for empty tokenization, pads dynamically and encodes in batches of 32. Native upload checks vector count. OCR additionally enforces dimension 128. The store receives text, IDs, filename, page, chunk index, embeddings and OCR metadata where applicable. No persistent original file, page offset, bounding box, document catalog, or source link is produced. See `src/document_agent/embedding.py:17–47`, `src/document_agent/api.py:79–93`, `src/document_agent/api_indra.py:46–58`, and `src/document_agent/store.py:19–31,55–66`.

## 6. Retrieval and question-answering pipeline

The user submits a query and optional mode/top-k from the Research screen. `SearchRequest` enforces a string length of 2–500 and top-k 1–20, default 5, with BM25 as default mode. There is no trim or semantic check at the API boundary. The route selects a single retrieval mode and returns rank, score rounded to five decimals, filename, page, chunk ID and full chunk text. The UI renders reference numbers, snippets, page and score and stores search history in the tab's session storage. See `src/document_agent/api.py:48–51,96–121` and `frontend/src/pages/research.tsx:10–75`.

Page-level reference labels are **implemented**. Clickable citations to exact source pages are **missing** because there are no retained originals, access-controlled source URLs, or source download routes. Search results omit the explicit document ID and OCR metadata even though the backing row can contain them. Cross-turn context and generated answers are **missing**. The latest user text is the entire retrieval query.

## 7. Machine learning architecture audit

| Model / loaded checkpoint family | Architecture and verified parameter count | Tokenizer, input and output |
|---|---|---|
| V1 `checkpoints/best_encoder.pt` | `BiGRUEncoder`, learned 64-wide embedding, one bidirectional GRU with 64 units per direction, masked mean, 128→128 projection, L2 normalization. 829,056 trainable parameters with 11,916 vocabulary entries. | NFC + lowercase regex word tokens, PAD 0 and UNK 1, 96-token cap, IDs `[B,T]` and lengths `[B]` → `[B,128]`. |
| V1 `encoder_first_experiment.pt` and root `smoke_test.pt` | Same V1 architecture with 831,680 parameters and 11,957 vocabulary entries, matching the backup vocabulary size. | Same saved 96-token cap. Vocabulary size agreement alone leaves exact historical token-ID provenance unverified. |
| V2, V2 Extended, V3 Control and V3 Mined | Same `BiGRUEncoderV2` in all four stages. 8,000×64 embeddings, 64 hidden units each direction, packed GRU, length-masked mean, 128→128 projection and L2 normalization. Dropout 0.2 on embedding and pooled features. 578,432 trainable parameters. | Byte-level BPE, NFC, case preserved, no prefix space, PAD 0 and UNK 1, no added sequence markers. Same `[B,T]` plus lengths interface and 128D output. All checked checkpoints cap at 192 tokens. |
| V4 `v4_reranker/best.pt` and `smoke.pt` | `JointBiGRUReranker` initializes embedding and GRU from project V3 Control. Joint 64-wide embedding and BiGRU-64 per direction. Separate masked means produce two 128D vectors excluding the separator. Concatenation with absolute difference and elementwise product yields 512 features. LayerNorm, 512→64→1 GELU head and dropout 0.2 yield an unbounded scalar logit. 595,841 trainable parameters. | Same BPE plus reused UNK ID as separator. Query ≤48 IDs, total query + separator + passage ≤192 IDs, so passage budget varies from 143 to 190 IDs. Inputs are paired IDs, total lengths and query lengths. Output shape is `[B]`. No unit normalization of output. |

Sources: `src/model/encoder.py:8–40`, `src/training/train.py:26–29,61–77`, `src/model/encoder_v2.py:11–51`, `src/model/reranker_v4.py:13–90`, `scripts/train_tokenizer_v2.py:15–22,72–84` and `scripts/train_reranker_v4.py:112–131`. The tokenizer trains on all three fields of the V2 training split, using minimum frequency 2 and a full initial byte alphabet. Saved statistics report 0.0% UNK at reported precision on train and validation. Their 128-token length statistic is a diagnostic threshold. The current serving cap is 192.

## 8. Training and evaluation methodology

Defaults below describe the checked-in commands. Checkpoint metadata verifies architecture, selected epoch where saved, and some settings. It does not consistently record the complete invocation or loss curves.

| Run | Objective, sampling and optimizer | Default schedule and saved selection |
|---|---|---|
| V1 | Temperature 0.1, two-logit cross-entropy over each query's one explicit positive and negative, normalized dot products. AdamW at 1e-3 with library-default decay, gradient clipping at 1.0 and no explicit dropout. | Batch 32, 5 planned epochs. Best validation pairwise accuracy, tie broken by loss. Best epoch absent. Legacy evaluator ranks the validation passage pool. See `src/training/train.py:83–117,120–205` and `scripts/evaluate_retrieval.py:81–147`. |
| V2 | Temperature 0.1, cross-entropy over in-batch positive and annotated negative columns. Diagonal target with exact duplicate/same-query positive masking and exact own-positive-as-negative masking. AdamW 3e-4, decay 0.01, dropout 0.2 and clipping 1.0. | Batch 16, 4 epochs, seed 42, patience 2, lowest validation contrastive loss. Best epoch 4. See `src/training/train_v2.py:77–123,126–203`. |
| V2 Extended | V2 objective and regularization, reinitialized AdamW at 1e-4 and decay 0.01. Starts from local V2 best weights. | Batch 16, up to 4 additional epochs, seed 43, patience 2. Saves only when improving validation loss over the starting checkpoint. Selected cumulative epoch 8. The two full extension files are byte-identical. See `scripts/continue_v2_training.py:30–38,56–123`. |
| V3 Control / Mined | Multi-positive log-sum-exp objective at temperature 0.1. Positives use a normalized query/passages label map and known positives are masked in negative columns. Control uses annotated and in-batch negatives. Mined adds unjudged in-batch candidates with log weight corresponding to 0.25 and masks missing/known-positive candidates. AdamW 1e-4, decay 0.01, dropout 0.2 and clip 1.0. | Both initialized from V2 Extended. Batch 16, 2 epochs, seed 44, patience 2. Select validation contrastive loss with mined candidates disabled for both variants. Both selected epoch 2. See `scripts/train_v3_experiment.py:66–118,152–183,208–282`. |
| V4 | Pairwise softplus of negative score minus positive score, using each original annotated triplet. AdamW 2e-4, decay 0.01, dropout 0.2 and clip 1.0. Fine-tunes copied embedding and GRU along with a new head. | Batch 16, 2 epochs, seed 42, patience 2, minimum validation pairwise loss. Selected epoch 2. Evaluates reranking within BM25 top-20 and rank blends. See `scripts/train_reranker_v4.py:75–105,119–175` and `scripts/evaluate_reranker_v4.py:92–145`. |

**Data lineage.** `data/raw/mmarco_french_v2.metadata.json` identifies the source as a French mMARCO sample drawn from upstream training shards via a buffered stream shuffle. The audit counted 20,000 raw rows, 16,000 prepared train rows and 2,000 validation rows. The 2,000 held-out rows are reported in `data/processed/v2/split_metadata.json`. The held-out file was identified by path and size alone. The split builder groups connected components of normalized queries and positive/negative passages and verifies cross-split normalized overlap. A local check confirmed zero normalized exact query or passage overlap between train and validation. It found 114 train and 10 validation queries with multiple annotated positives, zero exact normalized duplicate triplets and zero within-query exact normalized positive/negative conflicts in both splits. Train and validation still share the same upstream sample protocol. Near-duplicate and semantic contamination remain unverified. See `scripts/collect_mmarco_v2.py:53–124` and `scripts/prepare_mmarco_v2.py:26–156`.

**Mining.** Sparse BM25 searches up to 100 candidates drawn from 3,967 normalized training negatives after excluding globally known positives. The miner excludes query-specific explicit negatives from the additional candidates and filters candidates with Jaccard overlap above the configured threshold of 0.75 against gold positives. It keeps up to one candidate per normalized query by default. The full manifest reports 15,111 covered queries of 15,470 and 15,626 rows with candidates. An in-memory comparison verified all 16,000 original triplets and their order were preserved. The mining manifest hash matches the current V2 train file. Both V3 full checkpoints reference the current mined container hash. The control trainer consumes the container after checking triplet identity and ignores the extra candidate field in collation. Neither checkpoint hash implies human relevance judgments. Review exports are present. Completed judgments and their use in training are unverified. See `scripts/mine_hard_negatives_v3.py:65–91,94–177,190–266` and `scripts/train_v3_experiment.py:223–246,274–281`.

**Comparable evaluation.** V2, extension and V3 scripts select 300 sorted validation queries with seed 42, rank the same 2,438 sorted unique passage texts drawn from positive and negative fields of the full validation split, and use annotated positives grouped by query. There are 1,954 distinct validation questions and three multi-positive queries in the sampled 300. Dense scores use normalized dot products. Metrics use stable rank sorting, macro Recall@1/5, MRR@10 and binary nDCG@10. V4 uses the same source queries, corpus, judgments and BM25 baseline, then scores only the top-20 pool. This is directly comparable as a pipeline on these judgments, while its candidate coverage is bounded by BM25. No standalone full-corpus V4 retrieval measure is present. See `scripts/evaluate_retrieval_v2.py:54–125,128–190`, `scripts/compare_v2_checkpoints.py:27–48,50–105`, `scripts/compare_v3_experiment.py:24–68`, and `scripts/evaluate_reranker_v4.py:92–145`.

## 9. Existing experimental results

| Configuration | Recall@1 | Recall@5 | MRR@10 | nDCG@10 | Artifact |
|---|---:|---:|---:|---:|---|
| BM25 | 0.6400 | **0.8667** | 0.7372 | 0.7734 | `reports/v2/validation_retrieval_metrics.json` and later comparisons |
| V2 | 0.1133 | 0.2533 | 0.1786 | 0.2126 | `reports/v2/validation_retrieval_metrics.json` |
| V2 Extended | 0.1400 | 0.2750 | 0.2040 | 0.2417 | `reports/v2_extension/validation_comparison.json` |
| V3 Control | 0.1500 | 0.2900 | 0.2121 | 0.2488 | `reports/v3/retrieval_comparison.json` |
| V3 Mined | 0.1367 | 0.2933 | 0.2058 | 0.2440 | `reports/v3/retrieval_comparison.json` |
| V2 + BM25 weighted RRF, BM25 weight 0.85, k=60 | 0.5183 | 0.8333 | 0.6557 | 0.7149 | `reports/v2/hybrid_validation_diagnostic.json` |
| V4 pure reranking within BM25 top 20 | 0.1733 | 0.5100 | 0.3269 | 0.4216 | `reports/v4/reranker_validation.json` |
| V4 rank blend at alpha 0.1 within BM25 top 20 | 0.6467 | 0.8600 | 0.7398 | 0.7752 | `reports/v4/reranker_validation.json` |

The V2 fusion diagnostic records 186 BM25-only hits, 1 neural-only hit, 75 hits from both and 38 from neither at five. V3 Mined gains 0.33 percentage points of Recall@5 over Control while losing Recall@1 and both rank-sensitive metrics. The artifacts supply no variance estimate, paired intervals, or multiple training seeds. The V4 top-20 oracle Recall@5 is 0.9167, a label-based upper bound given that candidate pool. BM25 Hit@5 is 0.8700. The audit reproduced the BM25 row and all five published pool-size entries for k=5, 10, 20, 50 and 100 from validation in memory. Neural metrics were inspected as saved artifacts and were not rescored in full. Legacy checkpoints store pairwise validation accuracy of 0.555 (current V1 best), 0.885 (first experiment), and 0.625 (smoke). V2, Extended, V3 Control and V3 Mined store 0.7155, 0.7195, 0.7220 and 0.7205 respectively. Those metadata fields measure ordering of each explicit pair.

## 10. MongoDB and retrieval audit

| Component | Status | Current behavior |
|---|---|---|
| BM25 API | **Implemented** | Fetches all chunks and rebuilds postings per request. Unicode word regex with internal straight/curly apostrophes and `casefold()`. No stemming, stopword removal or accent strip. Uses unique query terms, k1 1.5, b 0.75, smoothed log IDF, descending score and chunk-ID tie-break. Drops nonpositive scores. `src/document_agent/bm25.py:9–31`. |
| Local vector | **Implemented** | Same encoder for queries and indexing. In-process exhaustive dot products over stored vectors with matching dimension, equivalent to cosine for unit vectors. Descending score and chunk-ID tie-break. Missing/wrong-length vectors are skipped. It can rank zero or negative scores. Can use either storage backend because it calls `all_chunks()`. `src/document_agent/api.py:100–104`, `src/document_agent/bm25.py:34–45`. |
| Atlas vector integration | **Implemented**, deployment **unverified** | Index script defines a 128D cosine `embedding` field. Query uses `$vectorSearch`, `numCandidates=max(20*k,100)`, `limit=k`, and Atlas `vectorSearchScore`; no document or tenant filter. Index script checks by name and provides no definition/readiness reconciliation. It was not run. `scripts/create_atlas_vector_index.py:16–27`, `src/document_agent/store.py:68–76`. |
| Hybrid and reranking | **Partially implemented** | Weighted RRF and V4 rank mixtures run in offline scripts. No fused/adaptive mode or reranking call in the API. `scripts/analyze_complementarity_v2.py:29–55`, `scripts/evaluate_reranker_v4.py:26–46,128–145`, `src/document_agent/api.py:48–51,96–112`. |

MongoDB uses a lazily cached store per process with a 7-second server-selection timeout. Constructor pings and creates an ordinary unique index on `chunk_id` and an index on `document_id`. The collection is shared. Each first search, upload or document list can initialize it. There is no explicit FastAPI lifespan close hook. The list endpoint groups by document ID and sorts by filename. The JSON store writes a temporary sibling file then replaces the target. Neither store's chunk row carries a model/tokenizer fingerprint. See `src/document_agent/api.py:20–45,63–68` and `src/document_agent/store.py:14–31,41–66`.

## 11. OCR and document processing audit

**Implemented** support covers native PDF, scanned PDF through the dedicated route, and jpg/jpeg/png/webp/bmp/tif/tiff at the OCR API. The React validator offers PDF, PNG and JPEG. The adapter uses Pillow verification and nominal dimensions, including first-frame dimensions multiplied by frame count. It uses PyMuPDF to check OCR PDF page count and password protection, then Indra `mode="auto"`, math disabled, and a default two threads constrained to 1–8. Preview is read-only with respect to document storage. The OCR cap is 2,000 chunks. Native PDF ingestion has per-file bytes and page limits and no equivalent chunk cap. See `src/document_agent/ocr_ingest.py:18–71,99–122`, `src/document_agent/pdf_ingest.py:8–9,38–72` and `frontend/src/api.ts:90–95`.

Metadata preserves physical page ordinals, filename, content hash, chunk IDs and OCR source tags. It does not preserve PDF logical page labels, extraction offsets/boxes, original file, document title/author or upload time. The UI inventory renders server metadata and keeps extra facts from uploads during the current workspace session. Precise page labels are available for returned snippets. A durable page target with a verifiable quote requires authorized source storage and stable page identifiers. Quality on handwritten, mixed-layout, scanned multi-page and large PDFs is **unverified**. The smoke test established a single printed PNG path only.

## 12. API endpoints and their current status

| Route | Status | Behavior and evidence |
|---|---|---|
| `GET /health` | **Implemented** | Liveness and default checkpoint file existence. Smoke returned 200. `src/document_agent/api.py:57–60`. |
| `GET /documents` | **Implemented** | Aggregated document ID, filename and chunk count. Store failures return 503. `src/document_agent/api.py:63–68`. |
| `POST /documents/upload` | **Implemented** | Multipart native PDF. Real-model smoke returned 200 using memory storage. `src/document_agent/api.py:71–93`. |
| `POST /search` | **Implemented** | BM25 and local vector returned the indexed page. Atlas on local storage returned the expected 400. Live Atlas **unverified**. `src/document_agent/api.py:96–121`. |
| `POST /ocr/preview` | **Implemented** via OCR entry point | Actual cached OCR preview returned 200. `src/document_agent/api_indra.py:30–43`. |
| `POST /documents/upload-ocr` | **Implemented** via OCR entry point | Tests exercise storage wiring with stubs, while production persistence is **unverified**. `src/document_agent/api_indra.py:46–70`. |
| `POST /answer` | **Missing** | Absent from OpenAPI and returned 404. Optional import target is absent. `src/document_agent/api_indra.py:12–18`. |
| Source download, deletion, update and streaming | **Missing** | No corresponding application routes in `src/document_agent/api.py:54–121` or `src/document_agent/api_indra.py:30–70`. FastAPI's standard OpenAPI and interactive docs are available. |

## 13. Test execution results

| Verification | Result |
|---|---|
| `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` | **28 passed in 19.92 s.** Cache writes disabled and temporary files isolated. The suite includes a synthetic reranker unit test with optimizer steps. No project model was retrained. |
| `npm.cmd run test` in `frontend/` | **4 passed**, one test file. Vitest wall time 7.03 s. Node emitted a non-failing experimental localStorage warning. |
| Frontend `npm.cmd run typecheck` and `npm.cmd run lint` | Both completed successfully. Build was not run because the build script would write to the existing `frontend/dist/`. |
| Python `-m pip check` | No broken installed requirements. Runtime PDF smoke emitted a non-failing PyMuPDF `fitz` alias deprecation warning. |
| Local model load | All 14 checkpoints loaded with CPU `weights_only=True`, strict state-dict load and finite synthetic outputs. All V2–V4 checkpoint tokenizer hashes matched. V1 smoke used dimensions from checkpoint metadata/state and synthetic token IDs. |
| In-process API with memory storage | Imported OCR-enabled app, enumerated six application routes, obtained health 200, uploaded a single synthetic PDF with the real V3 encoder, and retrieved the same page via BM25 and local vector. Observed stored norm ≈1.000000. `/answer` returned 404. No app JSON data file was created. |
| Real offline OCR | With Hugging Face offline mode and cached weights, `/ocr/preview` returned 200 and recognized the expected text in a generated PNG as page 1. No model download or database write. |
| Dataset and benchmark check | Read train and validation only for evaluation. Reproduced BM25 metrics and candidate-pool metrics without running report-writing script mains. Checked tokenizer truncation and mining lineage in memory. |
| Atlas deployment | **Unverified.** The normal store initializer calls index creation after ping. It was deliberately not invoked against the configured database during the read-only audit. Actual permissions, connectivity, index status, dimensional compatibility of stored rows and ANN results remain unknown. |

The neural benchmark mains write fixed report paths and full V4 scores thousands of pairs. The audit used checkpoint execution and saved reports to verify the neural artifacts within Phase 0 limits. The independent test split was not opened, and no dependencies, checkpoints, datasets or existing reports were modified.

## 14. Confirmed bugs and technical weaknesses

| Severity | Finding and repository evidence |
|---|---|
| **High** | MongoDB replacement deletes the old document before inserting new chunks. Failure or concurrent reupload can remove the old version, leave partial chunks or cause duplicate-key errors. `src/document_agent/store.py:49–59`. |
| **High** | Shared unauthenticated endpoints expose upload, OCR, search and document enumeration. Search and listing have global scope. There is no server-side user isolation or rate limiting in the app. Exposure depends on network deployment. `src/document_agent/api.py:54–121`, `src/document_agent/api_indra.py:30–70`, `src/document_agent/store.py:52–76`. |
| **High** | PDF upload and search interpolate raw exception text into HTTP errors. This can reveal internal paths or service details. The UI suppresses unknown error strings, but the HTTP response is already exposed. No credential exposure was observed in the audit. `src/document_agent/api.py:87–90,113–116`, `src/document_agent/embedding.py:19–24`, `frontend/src/api.ts:53–61`. |
| **High** | Embedding compatibility is checked by token hash at load and vector length at scoring, but stored vectors lack model identity. A same-dimensional checkpoint switch can silently mix incompatible spaces. Re-uploading a subset leaves the remaining corpus unversioned. `src/document_agent/api.py:41–45,79–86,102–110`, `src/document_agent/api_indra.py:46–55`, `src/document_agent/bm25.py:34–45`. |
| **High** | Benchmark and serving BM25 differ in case conversion, floating-point scoring, ties and treatment of zero scores. The benchmark ranks full validation passages lexically while dense sees a prefix. Runtime ranks extracted chunks, not the mMARCO validation pool. This limits external validity, even though queries/candidates/qrels are shared within offline comparison. `scripts/evaluate_retrieval_v2.py:54–85,108–125,157–185`, `src/document_agent/bm25.py:9–31`, `src/document_agent/embedding.py:35–46`. |
| **High** | Native upload runs synchronous PDF parsing, CPU embeddings and storage writes directly in an async route. This can block unrelated requests on the same worker. BM25 and local vector pull all chunks including embeddings from MongoDB and sort the full corpus. `src/document_agent/api.py:71–86,96–110`, `src/document_agent/store.py:52–53`, `src/document_agent/bm25.py:13–45`. |
| **Medium** | JSON replacement is atomic at the file level, while the read–modify–write has no writer coordination. Concurrent distinct uploads can lose an update. `src/document_agent/store.py:14–31`. |
| **Medium** | `/health` reports success and tests only the default checkpoint path, even when an override is used or the database, tokenizer or index is unavailable. `src/document_agent/api.py:41–45,57–60`. Ordinary index creation is coupled to read traffic through the constructor. `src/document_agent/store.py:41–50`. |
| **Medium** | A 200-word chunk can exceed the tokenizer cap and remain visible to BM25 and citations while its tail is discarded by dense encoding. Actual validation truncation was 113/2,438 candidates and 96/1,962 unique positive passages at 192 IDs. No validation query exceeded 48 tokens. Deployment truncation rate and relevance effect are unverified. `src/document_agent/pdf_ingest.py:19–35`, `src/document_agent/embedding.py:35–46`, `src/model/reranker_v4.py:70–79`. |
| **Medium** | V2 masks exact duplicate positives and same-query positive columns, but a batch negative matching a different known positive for the same query can remain in the denominator. Multiple annotated positives occur in the train split. Frequency of this exact collision during actual batches is unverified. V3 uses a split-wide normalized label map but repeated candidate columns still contribute multiplicity. `src/training/train_v2.py:77–101`, `scripts/train_v3_experiment.py:66–115`. |
| **Medium** | The evaluated BM25 baseline keeps zero-score ties. V4 stores sentinels for candidates outside the pool, while the shared evaluator always takes up to ten. If a rerank is run with k=5–9, unsupported ranks can enter MRR@10 or nDCG@10, and the alpha-zero sanity check can then fail. The reported top-20 run avoids this condition. `scripts/evaluate_reranker_v4.py:33–46,83–89,142–145`, `scripts/evaluate_retrieval_v2.py:108–125`. |
| **Medium** | Report writers use fixed paths and record only part of the evidence needed to reconstruct a run. Python ML dependencies and exact dataset revision are incompletely pinned. Checkpoint selection uses pairwise or contrastive validation objectives rather than corpus ranking metrics. No epoch curves, run command manifests or confidence intervals are present. `scripts/collect_mmarco_v2.py:53–74,118–124`, `scripts/evaluate_retrieval_v2.py:203–211`, `scripts/compare_v3_experiment.py:55–71`, `src/training/train_v2.py:184–198`, `requirements_document_agent.txt:1–8`. |
| **Medium** | Chunk IDs preserve ordinal page metadata but source bytes and links are absent; the API drops explicit retrieval provenance fields. Native extraction skips scan-only pages and does not report partial coverage. `src/document_agent/pdf_ingest.py:55–72`, `src/document_agent/ocr_ingest.py:80–93`, `src/document_agent/api.py:117–121`. |
| **Medium** | Multipart byte limits are checked while reading the parsed upload, with no app-level aggregate admission control. OCR frame checks use the first frame's dimensions as a proxy for all frames, and OCR PDF validation has a page limit but no raster pixel budget in the adapter. Long OCR work can consume worker threads. `src/document_agent/api.py:71–78`, `src/document_agent/api_indra.py:21–38,61–70`, `src/document_agent/ocr_ingest.py:35–70`. |
| **Low** | Inconsistent error contracts: broad error mapping, no app-specific structured logging at reviewed handlers, and OCR's “see server logs” response has no corresponding explicit log statement in the adapter. Search and response payloads have no dedicated server response schemas. `src/document_agent/api.py:48–51,63–121`, `src/document_agent/api_indra.py:30–70`. |
| **Low** | React rejects several OCR formats accepted by the API. Native PDF text-free message calls OCR absent even in the add-on app. PyMuPDF deprecates the installed `fitz` alias, as observed during the smoke. `frontend/src/api.ts:90–95`, `src/document_agent/ocr_ingest.py:18–19,45`, `src/document_agent/pdf_ingest.py:45,70–71`. |

No critical fault was demonstrated in the local verification scope. The V1 trainer and validators remain relevant for historical reproducibility. The legacy scripts, V1 model and V4 reranker have no live serving call path. Tight couplings include OCR route registration by mutating a shared app, direct ingestion-to-model-to-store calls, duplicated vector validation across uploads, MongoDB type gating in the route and duplicated lexical implementations across serving, evaluation and mining.

## 15. Unverified hypotheses about the retrieval gap

| Hypothesis | What is established and how to test later |
|---|---|
| Strong lexical shortcuts in the sampled task | BM25 outperforms each learned run on a fixed small pool, and V2 contributes just one neural-only hit. The causal effect of lexical overlap is unknown. Stratify paired outcomes by overlap, rare terms and paraphrase length on development data, and annotate disagreement cases. |
| Dense truncation suppresses relevant evidence | Truncation is measured above. Test a matched passage-prefix BM25 ablation, relevance position by answer span, and token-budgeted chunks in a labeled deployment-domain development set. |
| Incomplete qrels and unjudged negatives penalize semantic matches | The evaluator considers only recorded positives. Mining produces unjudged candidates and V2/V3 still make assumptions about in-batch negatives. Blindly judge paired disagreements and a stratified sample of mined candidates. Avoid labeling a passage wrong solely because a model retrieved it. |
| Exposure to benchmark-like BM25 confusers is limited | V4 trains pairwise on annotated triplets and evaluates on BM25-selected pools. That distribution shift may explain weak reranking. Compare judged BM25 confusers against original negatives using the same development candidates. |
| Generalization or optimization limits | Small models, short runs and a corpus-ranked deployment objective differ from triplet training. No training curves or multi-seed uncertainty are present. Pairwise checkpoints show learning but do not establish overfitting. Compare train/validation curves and corpus metrics under fixed compute when authorized. |
| Near duplicates, evaluation alternatives or historical V1 split effects | V2 exact train–validation checks passed. Semantic overlap and historical V1 split provenance require more evidence. Verify source/group IDs and near duplicates in development data. Keep held-out data sealed until the protocol is frozen. |

The reviewed V2/V3 losses match their stated formulations. Packed recurrent states and length masks agree with the collators and padding tests. L2 normalization is explicit and the serving smoke confirmed a unit-length vector. Training, evaluation and serving align on V2-family tokenizer, truncation, padding and inference mode. The audit found no evidence that an incorrect recurrent mask, pooling denominator, missing normalizer or failed checkpoint load explains the score gap.

## 16. Security and performance risks

- Bind the current shared service to a controlled environment until identities and document-level access checks are in place. Error sanitization, scoped index privileges and explicit readiness should precede external deployment. Keep environment values outside reports and history. A secret-free example config and redacted startup logs would improve handoff.
- Measure peak RAM, CPU and latency by file type, pages, number of chunks and request concurrency. Model inference batches are bounded, but per-upload chunks, LocalStore rereads and MongoDB full-corpus transfers can dominate RAM. Thread counts are process-wide for Torch and per converter for OCR. Multiple API workers replicate caches.
- OCR preview and upload repeat extraction. Benchmark cold and warm paths with local weights, use representative image dimensions and page layouts, and bound concurrency separately from lightweight reads. The single-image smoke provides functionality evidence only.
- Add failure injection around writes and bounded reading of uploaded media. Operational coverage currently lacks multi-user, concurrent write, Atlas readiness and load cases. Security review used source inspection and normal local flows.

## 17. Missing functionality

| Feature | Status |
|---|---|
| Local PDF extraction, lexical search, vector scoring and traceable page snippets | **Implemented** |
| OCR preview and OCR-to-chunk integration | **Implemented**. Representative scanned PDF accuracy and production write behavior are **unverified**. |
| Atlas integration | Query and index spec **implemented**. Online readiness, index configuration and stored embedding provenance **unverified**. |
| Adaptive hybrid retrieval, gating, runtime fusion, rank explanations and V4 reranking | Offline fusion/reranking **partially implemented**. Runtime selection and explanations **missing**. |
| LLM provider, prompt templates, context assembly, generated citations and answer endpoint | **Missing**. There is no provider configuration, generator or orchestration code in the live entry points. |
| Conversation and grounding | Retrieval history is **implemented** client-side. Server-side conversation state, sufficiency checks, abstention, hallucination mitigation and streaming are **missing**. |
| Durable citations, original storage and document lifecycle | Page labels **implemented**. Clickable page URLs, source retrieval, lineage, document-level access control and delete/update routes **missing**. |
| Scientific evaluation and deployment observability | Deterministic validation scripts, local artifacts and tests **implemented**. Complete reproducibility manifests, app-aligned judgments, resource baselines and final independent evaluation **missing** or **unverified**. |

## 18. Prioritized technical recommendations

1. **P0 — Establish provenance and safe storage.** Record a versioned repository baseline, a repro environment and artifact hashes. Add a serving model fingerprint to persisted vectors and design migration and rollback behavior before changing the embedding checkpoint. Harden MongoDB and JSON replacement semantics and separate index administration from normal requests. Gate deployment on access controls and sanitized errors.
2. **P0 — Freeze the evaluation protocol.** Keep the existing BM25 and custom BiGRU as named baselines. Define query IDs, corpus/chunk IDs, qrels, deterministic ties and metrics, then compare the exact application scorer with the historical evaluator. Record results in new run-specific outputs. Keep fixed development data and independent test access rules.
3. **P1 — Make ingestion and retrieval robust.** Record extraction coverage, source links and offsets. Measure token budget coverage. Separate blocking work from the async path, make OCR capacity explicit and add retrieval instrumentation before optimizing.
4. **P1 — Test adaptive fusion and reranking offline.** Benchmark against BM25 by paired per-query deltas and resource cost. Use judged disagreements and candidate coverage to decide when dense or rerank adds value. Retain a BM25 path when neural stages fail or exceed latency budget.
5. **P2 — Add cited generation after retrieval gates pass.** Introduce bounded context construction, explicit evidence sufficiency and abstention, citation verification and evaluation against the actual source text.

## 19. Proposed incremental implementation roadmap

| Phase | Proposed scope |
|---|---|
| 1 — Reproducible retrieval foundation | Pin runtime and ML environments, record source/data/model manifests, capture app-aligned BM25 and V3 baselines, add run-specific reporting, define storage and checkpoint compatibility contracts, and protect the test split. |
| 2 — Reliable ingestion and serving | Implement coordinated storage replacement, index checks, provenance fields, source page links, bounded background processing and deployment security controls. Benchmark resource consumption with representative PDFs and images. |
| 3 — Adaptive hybrid retrieval | Compare fixed fusion, calibrated routing and optionally limited V4 reranking on development data. Keep explicit fallbacks and log why a candidate was selected. |
| 4 — Grounded answer generation | Build context assembly, answer/citation contracts, abstention and independent evaluation of support and source accuracy. Add streaming only where it fits the product and resource goals. |
| 5 — Frozen independent evaluation | Freeze checkpoint, tokenizer, corpus, routing/prompt settings and thresholds before opening the official held-out split. Evaluate once under the registered protocol and report uncertainty, coverage and failure cases. Use separate labeled document-domain examples to validate OCR and page citations. |

## 20. Criteria for validating each future phase

| Phase | Evidence required to close |
|---|---|
| 1 | On a clean environment, a colleague can load checkpoints and recreate the current historical BM25 baseline. App-aligned scorer and qrels are versioned, with recorded differences from historical ranking. Baseline and artifact hashes are preserved. No held-out access occurred during development. |
| 2 | Failure and concurrent-write tests demonstrate complete old-or-new document visibility. Model mismatch fails clearly. A source link opens the correct page for native and scanned documents. Isolated Atlas checks verify index dimension, readiness and scoped access. CPU/RAM and p95 latency are recorded against agreed budgets. |
| 3 | Under a preregistered development protocol, adaptive retrieval demonstrates a paired improvement or meets a documented quality/latency tradeoff versus BM25. Report Recall@k, MRR, nDCG, coverage, uncertainty and failure breakdowns. Routing and fallback tests pass on the serving entry point. |
| 4 | Blind evaluation measures answer correctness, citation support and page precision, abstention on unanswerable queries and robustness to conflicting or untrusted passage text. Context and response cost stay inside defined budgets. |
| 5 | Frozen configuration and dataset fingerprints match the declared protocol, test results are reported separately from development runs, and any post-test tuning uses a new independent evaluation plan. |

Phase 0 stops at this report.
