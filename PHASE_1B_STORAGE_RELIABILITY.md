# Phase 1B — Embedding provenance and storage reliability

## Executive summary

PDF and OCR uploads now stage immutable document generations, validate the replacement, then publish it with a single catalog pointer update. BM25 searches the captured active generations and eligible legacy text. Dense search additionally requires a matching registered embedding manifest and valid unit vectors. The default retriever remains BM25 and the serving encoder remains the custom V3 Control checkpoint.

The previous store deleted MongoDB chunks before inserting replacements, while local JSON used an uncoordinated read–modify–write. Both allowed comparisons between unrelated same-dimensional embeddings. Phase 1B replaces those mechanisms without requiring a multi-document MongoDB transaction or adding a dependency. The repository is still untracked on an unborn master branch. There is no reliable commit baseline.

## Updated architecture

```mermaid
flowchart LR
    UI["React workspace"] --> API["FastAPI"]
    API --> Ingest["PDF or Indra OCR"]
    Ingest --> Encoder["Custom BiGRU and embedding manifest"]
    Encoder --> Stage["Sealed immutable generation"]
    Stage --> Catalog["Document catalog and activation receipt"]
    API --> Snapshot["Resolve active generation per document"]
    Catalog --> Snapshot
    Legacy["Retained legacy chunks"] --> Snapshot
    Snapshot --> BM25["BM25"]
    Snapshot --> Compatible["Registry, embedding space and numerical checks"]
    Compatible --> Local["Exhaustive local vector search"]
    Compatible --> Atlas["Atlas exact vector search with coverage check"]
    Atlas -->|Coverage unavailable| Local
```

The shared upload path is in `src/document_agent/indexing.py:9`. PDF upload uses the threadpool in `src/document_agent/api.py:109`. OCR upload delegates to the same publication logic in `src/document_agent/api_indra.py:47`. Search, including optional `document_id` scope, is wired in `src/document_agent/api.py:128`. Existing routes and page fields are preserved. Upload and search add generation and document identifiers, while the list adds provenance indicators. `GET /documents?include_compatibility=true` loads the current manifest to classify each listed document as compatible, incompatible or unknown. Ordinary listing and BM25 remain independent of model readiness.

## Embedding manifest and validation

`src/document_agent/provenance.py:20` defines an immutable typed manifest. It includes schema version, model architecture and implementation version, both SHA-256 artifact fingerprints, vocabulary and special-token IDs, 192-token sequence limit, embedding and recurrent widths, output dimensions, dropout, pooling, normalization, vector representation, similarity and preprocessing version. The serving encoder reads each artifact once and loads the same bytes it fingerprints. It checks the tokenizer against the checkpoint and derives dimensions and vocabulary size from loaded objects. The application already caches the encoder per process, so query handling performs no artifact hashing. The identity uses SHA-256 over the canonical, sorted-key UTF-8 JSON of all manifest fields. Paths and timestamps are separate. See `src/document_agent/embedding.py:24` and `src/document_agent/provenance.py:54`.

Document vectors are checked before staging. Query vectors are checked before scoring. Dense retrieval requires a registry record whose contents agree with the running manifest, a versioned active generation, matching space IDs and a valid vector. Validation rejects wrong dimensions, nonnumeric or non-finite values, and absolute L2 norm error above 0.0001. Phase 1A’s observed maximum was about 0.00000012. No vectors are modified during validation. Local dot product orders unit vectors by cosine similarity. Atlas uses its cosine score.

### Example manifest from V3 Control

```json
{
  "embedding_space_id": "dcaba3359a50e93e9b55b3ef7106cc57575ccd0e13a3ca2ce607918c13f5b880",
  "schema_version": 1,
  "architecture": "BiGRUEncoderV2",
  "model_version": "1",
  "checkpoint_sha256": "4392d79c9f93997313bc5c3a7f17a6492f5be41dfc106f2981a18caf8372182a",
  "tokenizer_sha256": "613bbaef4682ee7a6c25e90953ee6dddb260694bc3a932b333625f2388ecc2bd",
  "vocabulary_size": 8000,
  "max_sequence_length": 192,
  "dimensions": 128,
  "token_embedding_width": 64,
  "hidden_width": 64,
  "dropout": 0.2,
  "pad_id": 0,
  "unk_id": 1,
  "pooling": "length-masked mean",
  "normalization": "L2",
  "similarity": "cosine",
  "preprocessing_version": "byte-bpe-nfc-case-preserved-prefix-right-pad-v1",
  "numeric_representation": "float32"
}
```

The regression artifact records the complete manifest and its computed space ID. The preprocessing version covers NFC ByteLevel BPE, case preservation, no added special tokens or prefix space, UNK fallback, prefix truncation and sequence-length-based right padding. Increment the version when those semantics change.

## Storage schemas and publication

| Record | MongoDB name relative to the configured chunks collection | Important fields |
|---|---|---|
| Catalog | `__documents` | Logical document ID as primary key, active generation, revision, active embedding space and expected chunk count, filename, creation/update time and activation receipts. |
| Generation | `__generations` | Generation UUID as primary key, logical document ID, base revision, staging/failed/ready state, expected chunks, space ID, content fingerprint, extraction method and timestamps. |
| Chunk | `__versioned` | Physical primary key combines generation UUID and logical chunk ID. Logical chunk ID, document ID, generation ID, page, chunk index, original sanitized filename, text, vector and extraction metadata are retained. |
| Registry | `__manifests` | One validated manifest per embedding-space ID. |
| Legacy | Original chunks collection | Preserved separately. Its unversioned rows are eligible only while the captured catalog lacks a generation for their document. |

The upload contract keeps the existing SHA-256 of source bytes as the logical document ID. Reprocessing the same bytes can activate a new generation, including when the extractor or embedding checkpoint changes. Uploading different bytes still creates a separate document. Replacing the file behind a user-assigned stable ID would require a separate explicit operation that accepts both that ID and the new content digest.

Local storage accepts the original JSON array. Its first successful state write wraps legacy rows alongside the catalog, generations and registry. Each replacement writes and flushes a temporary sibling file before an atomic rename, with a cross-process OS lock on a separate file. Readers materialize one file revision. On POSIX the parent directory is also synced. A prior JSON application version only understands its original array, so rolling back software requires preserving an untouched pre-change file. The versioned backend is intended for local filesystems with working lock and rename semantics. On Windows an external reader holding a conflicting file handle may cause a publication error that requires reconciliation.

MongoDB stores each stage with acknowledged majority writes and reads from the primary with majority read concern. It reserves the generation before processing and claims the staging record before inserting chunks. It rereads inserted chunks, verifies counts and associations, and seals the generation before allowing publication. For a first upload, inserting the catalog record under its unique primary key is the CAS. A replacement uses one conditional update matching the document ID and expected revision. The update advances the revision and appends an activation receipt atomically. See `src/document_agent/store.py:103`, `src/document_agent/store.py:152`, `src/document_agent/store.py:261`, `src/document_agent/store.py:435` and `src/document_agent/store.py:455`.

```mermaid
sequenceDiagram
    participant U as Upload
    participant G as Generation store
    participant C as Catalog
    U->>C: Capture document revision
    U->>G: Reserve staging generation
    U->>U: Extract text and generate embeddings
    U->>G: Validate and persist every chunk
    G->>G: Verify completeness and seal
    G->>C: Compare and swap pointer and record receipt
    C-->>U: New generation active
    Note over G,C: Old generation retained for existing reads and rollback
```

MongoDB requests materialize a single captured pointer per document and fetch its immutable rows. A count mismatch fails the read rather than returning a partial active generation. Catalog capture is per document and does not promise a global point-in-time snapshot across concurrent updates to unrelated documents. Requests started before replacement can finish on their old generations. The store retains them for that purpose. Local reads use one complete JSON snapshot. There was no document deletion API before this phase. No deletion endpoint or background cleanup runs in Phase 1B.

## Concurrency, failure recovery and rollback

Two replacements starting at the same revision compete for one CAS. The winner publishes. The loser receives HTTP 409 and its staged generation stays invisible. A new intentional retry captures a fresh revision. Distinct documents have separate MongoDB CAS keys. The local file lock serializes state writes while revision checks still protect each document. Duplicate generation IDs are rejected. Registry upserts are idempotent. The application does not automatically replay full ingestion or reuse a partial generation ID.

```mermaid
flowchart TD
    Upload["Replacement in progress"] --> Failure{"Where did it fail?"}
    Failure -->|Before CAS| Hidden["Incomplete or sealed data remains hidden"]
    Failure -->|CAS conflict| Conflict["Return 409 and preserve published revision"]
    Failure -->|Acknowledgement lost| Read["Read atomically stored operation receipt"]
    Read -->|Receipt exists| Committed["Report committed generation"]
    Read -->|Unavailable or absent| Uncertain["Return activation_unconfirmed and operation ID"]
    Hidden --> Retain["Retain data for diagnosis"]
    Conflict --> Retain
    Uncertain --> Retain
```

A missing receipt after a timeout is an unresolved outcome, since the write may still complete. Use `activation_receipt(document_id, operation_id)` to inspect the persisted record. Upload operation IDs equal the generation UUID. Rollback operations have a separate ID because they can activate a generation that was previously active. The receipt survives a later replacement, so the currently active pointer alone does not decide whether an operation succeeded. Process interruption before CAS leaves invisible staging or ready records. An interrupted HTTP response after a successful CAS does not undo publication. Public errors carry stable codes. Server logs record the operation and exception type without raw driver messages. See `src/document_agent/store.py:130` and `src/document_agent/api.py:79`.

The operator rollback method verifies the target belongs to the document, was previously activated, has its complete chunk set and matches the supplied active manifest. The caller supplies the observed revision and the current application manifest. Rollback uses the same CAS and receipt path, keeps document identity and creation time, and restores the target generation's filename and page metadata. It is a storage method, with no public HTTP endpoint. All generations and receipts are retained indefinitely in this phase. The read-only retention classifier identifies active, previously active and unresolved generations. Before any future deletion, drain readers and writers, preserve rollback targets and reconcile uncertain operations. Storage and receipt growth need an explicit policy before sustained use.

## Atlas readiness and fallback

Use the versioned chunk collection and a vector search index on `embedding` with the active dimensions and cosine similarity. Both `generation_id` and `embedding_space_id` must be indexed as filter fields. The application checks the reported index type, definition, READY status and queryability, then prefilters an exact query by the captured generation IDs and space ID. READY alone is insufficient during indexing propagation. For up to 1,000 eligible rows, the query requests the full compatible snapshot and compares returned IDs with the authoritative snapshot before emitting top-k. Unexpected, missing or duplicate IDs invalidate the Atlas result. Filtering runs before ranking, so staging and retired rows have no budget in an accepted Atlas response. See `src/document_agent/store.py:376` and `src/document_agent/store.py:489`. [MongoDB exact vector search and prefilter documentation](https://www.mongodb.com/docs/vector-search/query/aggregation-stages/vector-search-stage/?deployment-type=atlas&embedding=byo&interface=driver&language=python)

Missing or incompatible index, insufficient coverage, unsupported exact search, operation errors or a larger snapshot produce deterministic exhaustive scoring over the same compatible rows. The response reports effective `mode: vector_local`, `requested_mode: vector_atlas` and a `fallback_reason`. BM25 does not inspect the vector index. No live Atlas or local MongoDB server was contacted. The installed driver is PyMongo 4.20.0, and Atlas behavior and real server concurrency require isolated integration verification. The exact membership check favors correctness for a small corpus and requires both local snapshot materialization and an Atlas query.

## Legacy inventory and future migration

The original chunk text and page metadata stay available to BM25. Unknown legacy vectors stay outside dense retrieval, regardless of dimensions. Import tools should never stamp the current fingerprint onto old vectors. The dry-run inventory accepts an existing local application JSON file or an authorized offline JSON export of legacy chunks. It prints manifest and per-document proposed actions and performs no writes or connections. Use the index planner to produce the definition for an explicitly named future isolated database.

```powershell
.\.venv\Scripts\python.exe scripts/inventory_document_embeddings.py --dry-run --local-json .\data\app\chunks.json
.\.venv\Scripts\python.exe scripts/create_atlas_vector_index.py --database pfa_phase1b_disposable --legacy-collection chunks
```

The inventory command requires an actual local store or offline export path. No application JSON store existed in the inspected checkout. On an authorized migration, take a backup and drain any pre-Phase 1B writers before enabling versioned publication. Inventory the target, read each document's stored text and metadata, and regenerate vectors using the intended checkpoint. Publish complete replacement generations through the same CAS, skip already compatible active documents on resume and retain the originals for reconciliation. Stored text suffices to re-embed existing chunks. It cannot recover original PDF bytes, text lost to OCR, source geometry or omitted pages. When original files exist, a controlled re-extraction can improve that coverage. In a disposable MongoDB environment, provision the new vector index separately and verify compatible-generation coverage and fallback before a real cutover. The application performs no automatic migration or DDL.

## Reproduction

```powershell
$env:PYTHONHASHSEED = '42'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe scripts/benchmark_retrieval_phase1a.py --seed 42 --max-queries 300 --threads 4 --batch-size 32 --historical-batch-size 48 --reranker-batch-size 32 --warmup 10 --output-dir reports/phase1b
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
Push-Location frontend
npm.cmd run test
npm.cmd run typecheck
npm.cmd run lint
Pop-Location
```

The runner reuses the Phase 1A candidate texts, IDs, qrels, historical helpers and retrieval scoring. Its BM25 fixture uses the active-pointer selector. Its dense fixtures publish and read complete generations from temporary JSON stores and time compatible-vector checks over preloaded snapshots. MongoDB, HTTP, file reads and OCR are outside the measured retrieval path. The immutable Phase 1A artifact remains available for comparison. To reproduce the focused timing run, add `--active-only` to the benchmark command shown above.

## Retrieval regression

The [full regression run](reports/phase1b/validation_20261202T234658Z_cfd45333.json) matched the Phase 1A corpus, query and relevance-judgment fingerprints. All historical and application-aligned quality metrics matched. The top-five BM25 and Control oracle union remained 87.67%.

| Application method | Recall@5 before / after | MRR@10 before / after | nDCG@10 before / after |
|---|---:|---:|---:|
| BM25 | 86.67% / 86.67% | .7372 / .7372 | .7734 / .7734 |
| V3 Control | 29.00% / 29.00% | .2121 / .2121 | .2488 / .2488 |

The initial full run found a dense latency regression while checking every eligible vector on every query. V3 Control measured 284.90/376.18 ms end-to-end median/p95 against 94.91/121.04 ms in Phase 1A, with unchanged quality. This run used Python generator loops for coordinate validation and norm summation. Replacing those loops with a built-in type scan and `math.hypot` keeps the same validation rules and numerical tolerance.

The [focused run with the optimized validator](reports/phase1b/validation_20261202T235529Z_94bec746.json) preserved the same rankings relative to the historical protocol and the same metrics for both methods. It used the same i7-4770HQ, four Torch threads, batch size 32, 10 warm-ups and 300 measured queries with 2,438 candidates.

| Warm service measurement | Phase 1A median / p95 | Phase 1B optimized median / p95 |
|---|---:|---:|
| BM25 end-to-end | 204.04 / 257.59 ms | 203.82 / 265.13 ms |
| V3 Control query encode and validate | 2.19 / 4.24 ms | 2.40 / 4.15 ms |
| V3 Control rank and validate candidates | 92.51 / 117.53 ms | 112.04 / 141.96 ms |
| V3 Control end-to-end | 94.91 / 121.04 ms | 114.61 / 145.64 ms |

The optimized dense median and p95 were both about 20% above the Phase 1A baseline. Vector encoding and row assembly took 3.17 s versus 3.50 s previously, with observed embedding throughput of about 770 versus 697 passages/s. Generation publication added 2.24 s for a 5.41 s total from encoding through publication. That publication measurement covers temporary local JSON validation and writes only. Phase 1A did not write a generation. The focused benchmark peaked at about 389 MiB working set and the earlier full Phase 1B run peaked at about 493 MiB. Their memory values reflect different workloads. These are single-run measurements rather than a throughput claim for production MongoDB.

## Automated verification

| Check | Phase 1A | Phase 1B |
|---|---:|---:|
| Python pytest | 34 passed | 62 passed in 14.36 s |
| Frontend Vitest | 4 passed | 4 passed |
| TypeScript and ESLint | Passed | Passed |

The existing PDF and OCR tests now use manifests and valid vectors with the storage contract. New tests exercise local disk and MongoDB collection doubles. They cover first publication, replacement, old snapshot visibility, incompatible spaces, legacy inventory, incomplete active snapshots, staging interruption, partial inserts, concurrent upload conflicts, rollback, receipt reconciliation, duplicate IDs, safe client errors, and explicit Atlas fallback. The dry-run inventory test checks that its source bytes and directory contents are preserved. The Atlas index planner was executed offline and printed the expected definition. A separate temporary-store smoke test used the actual V3 encoder and locally cached Indra with offline mode enabled. A synthetic PDF was uploaded and replaced, a synthetic PNG was indexed, and both local search modes returned only the two active generations with correct page metadata. The frontend emitted the previously observed non-failing Node localStorage warning. PyMuPDF emitted its existing `fitz` alias deprecation warning.

## Files and next phase

| Area | Files |
|---|---|
| Production | Modified `src/document_agent/api.py`, `api_indra.py`, `embedding.py` and `store.py` in the same directory. Added `src/document_agent/indexing.py` and `src/document_agent/provenance.py`. |
| Tools | Modified `scripts/create_atlas_vector_index.py` and `scripts/benchmark_retrieval_phase1a.py`. Added `scripts/inventory_document_embeddings.py`. |
| Tests | Added `tests/conftest.py` and `tests/test_storage_reliability.py`. Updated fixtures in `tests/test_document_agent_phase1.py` and `tests/test_indra_integration.py`. |
| Artifacts | This report, the full reproduction JSON and the optimized focused run JSON under `reports/phase1b/`. |

Before a live rollout, verify CAS and majority-read behavior against an isolated MongoDB replica set and test index propagation with a disposable Atlas index. Plan ordinary indexes on the versioned chunks' `generation_id` and the legacy collection's `document_id`; runtime initialization performs no index changes. MongoDB catalog receipts grow with write history and the local JSON store retains all generations and rewrites the file on each transition. Large deployments need bounded scans and an explicit retention and receipt-archival policy. Use the validation benchmark to protect quality while profiling storage and dense validation, then establish independently judged PDF/OCR development data before testing adaptive retrieval. Phase 1B stops at this report.
