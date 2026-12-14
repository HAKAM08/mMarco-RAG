# Phase 4 — Explainable RAG and private source viewer

## Executive summary

DocuMind AI returns structured factual claims with source associations. It retains newly uploaded originals by owner and immutable generation, and opens the cited physical page in the Research workspace. Native PDF chunks receive a highlight when the server can locate their text uniquely on the cited page. An authenticated HTTP run using local Qwen2.5 3B verified a supported answer, an abstention, the original bytes, the page highlight and cross-account denial.

## Starting architecture

The [audit](PROJECT_AUDIT.md) and reports for [retrieval](PHASE_1A_RETRIEVAL_BASELINE.md), [storage](PHASE_1B_STORAGE_RELIABILITY.md), [MongoDB](PHASE_1C_DATABASE_INTEGRATION.md), [advanced retrieval](PHASE_2_ADVANCED_RETRIEVAL.md), [authentication](PHASE_2_5_AUTHENTICATION.md) and [generation](PHASE_3_RAG_GENERATION.md) establish the starting point. Phase 3 already cited exact captured excerpts. Native PDF ingestion kept normalized page text. The Indra adapter kept text and pages from temporary files. Neither adapter persisted original bytes or text coordinates. Existing answer cards displayed excerpts, and OCR Studio previewed extracted text.

Phase 4 keeps original cached BM25 as the search and answer default. V3 Control, the custom 8,000-token byte-level tokenizer, embedding provenance and weighted experimental RRF stay in service. Qwen2.5 3B Q4_K_M remains the only generative model. The Phase 3 output adapter remains available to existing legacy and controlled providers. The public `answer`, `status` and `citations` fields remain compatible.

## Claim and evidence flow

```mermaid
flowchart LR
  A["Authenticated POST /answer"] --> R["Owner-scoped retrieval snapshot"]
  R --> C["Bounded evidence with immutable source IDs"]
  C --> G["Ollama and fr-claims-v1"]
  G --> V["Schema and source-reference validation"]
  V --> H["Optional literal consistency checks"]
  H --> P["Server assembles answer, inline citations and claim details"]
  P --> U["Research workspace"]
  U --> S["Published generation receipt and source SHA-256"]
  S --> T["Rasterized physical page and optional exact-text highlight"]
```

Ollama receives a versioned JSON schema for `claims`, `partial` and `conflict`. Each claim contains text and one or more request-local evidence IDs. The backend generates `C1`-style IDs, resolves all source metadata and produces the displayed answer from those same claims. Empty claims produce abstention. References are validated against the supplied context, whose document, generation, chunk, page and excerpt came from the owned snapshot. Unknown references, missing references and malformed output fail validation. Partial and conflict flags are model signals. A conflict flag requires at least two distinct citations. The response exposes evidence and results, with no model reasoning field.

| Layer | Result |
| --- | --- |
| Citation integrity | `source_validated` identifies an existing, nonempty piece of supplied evidence and preserves its generation, chunk, page and excerpt. |
| Claim coverage | Structured claims require citations before the backend renders inline markers. A multi-source claim can keep several references. Structural coverage applies to the claims actually emitted. It cannot split a compound statement the model places in one claim. |
| Experimental support checks | `verify_support: true` enables lightweight checks. A literal passage match gives `support_estimated`. Ambiguous or absent literal checks give `verification_unavailable`, with a warning where applicable. |

### Numbers, dates, quotations and identifiers

Numeric warnings cover a limited list of directly comparable unit spellings, including dimensions, examples, milliseconds, kilograms, euros and percentages. A warning requires one distinct stated value for the same unit on each side. This catches examples such as 128 versus 256 dimensions and 16,000 versus 20,000 examples for inspection. Source text can discuss different entities, rounded values, conversions and computations. Numeric mismatches therefore warn without removing claims. An ISO-format date missing from the evidence also warns. Technical identifiers remain in plain text and can participate in literal text matches. There is no general identifier equivalence, date parser, currency conversion or calculation verifier.

An explicit exact quotation must appear in one supplied excerpt using NFC and whitespace normalization. A failed quotation check removes the claim and rebuilds the response and citation list. The response becomes partial if other claims survive, or abstains if none survive. Marks inside technical terms can be ambiguous, which is one reason verification is opt-in. There is no extra LLM call and no regeneration loop. Neither literal matching nor a valid source reference is a factual verification verdict.

## Original storage and publication

The filesystem adapter writes the bytes and a bounded JSON metadata record under an application-controlled directory keyed by hexadecimal owner, document and generation IDs. Filenames are sanitized display metadata. Original MIME comes from inspected bytes and the validated ingestion route. The record includes length, physical page or frame count and SHA-256. The JSON backend uses `sources/` alongside its workspace directories. MongoDB deployments can configure `AGENT_SOURCE_DIR` on a persistent private volume shared by serving workers.

1. Reserve a new storage generation and run the existing extraction and embedding pipeline.
2. Write the original and metadata exclusively under that generation and flush both before attempting chunk publication.
3. Publish with the existing generation CAS and activation receipt. A failed original write abandons staging and leaves the previous active generation untouched.
4. Authorization requires a matching published receipt and ready generation. Reads validate the stored byte length and digest against the file metadata and the immutable generation fingerprint. Historical published generations remain accessible after replacement or rollback.

Never-published files remain private even when bytes exist. A failed or uncertain transaction may leave orphaned bytes, and cleanup requires a separate reconciled retention process. The implementation avoids deleting data during publication. Old generations lacking originals remain searchable and return an explicit source-unavailable response. There is no bulk migration or original reconstruction.

## Secure source endpoints

All routes use the existing session middleware and derive ownership from the authenticated workspace. The URL prefix is `/documents/{document_id}/generations/{generation_id}/source`.

| Route | Response |
| --- | --- |
| `GET <prefix>` | The validated original with its MIME and a sanitized attachment filename. |
| `GET <prefix>/metadata` | Original filename, MIME, byte count, page count, SHA-256 and matching document and generation IDs. |
| `GET <prefix>/pages/{page}` | An inline PNG and physical page count. Optional `chunk_id` and `excerpt_chars` constrain the overlay to the authoritative chunk and excerpt prefix. |

Responses use `no-store` and `nosniff`. Original downloads use a sandboxed content policy and previews contain raster pixels. Unknown owners, generations, staging files, invalid path components and unavailable originals receive non-disclosing errors. Source reads are capped at the existing 12 MiB upload limit and verified before serving. HTTP ranges are not implemented. Rendering is serialized per worker to limit preview memory and CPU concurrency. The source directory belongs outside any public web root and should be protected by deployment filesystem permissions and backups.

## Viewer and evidence geometry

No frontend dependency was added. The integrated viewer uses PyMuPDF and Pillow to produce bounded, same-origin PNG previews for PDF pages and image frames. The React panel displays filename, page count, previous/next navigation, zoom, loading and errors, close control and the exact evidence excerpt. The inline reference or card opens the pinned generation. If a document has no original, the excerpt remains available. Account changes invalidate in-flight requests, and the viewer aborts loads and revokes blob URLs on removal. The panel navigates by physical page number.

Native highlights use word boxes re-extracted from the original PDF at request time. NFC normalization and ordered token matching must yield exactly one contiguous match for the full recorded chunk. Word boxes are transformed by the page rotation and render scale. Truncated excerpts highlight only their matching prefix. Repeated matches, mismatched extraction order on complex layouts, missing boxes or out-of-page rectangles fall back to excerpt-only evidence. Indra integration supplies page text, so OCR PDFs and images open the correct page or frame without an overlay. Printed page labels and selectable PDF text are outside this raster viewer. [PyMuPDF page coordinates](https://pymupdf.readthedocs.io/en/latest/page.html)

## Human annotation workflow

The [synthetic pilot](reports/phase4/pilot-final/pilot.json) has **38 draft questions** across five PDFs and a rendered scan image. Its [CSV](reports/phase4/pilot-final/annotations.csv) has one row per evidence group, and the matching originals are under `reports/phase4/pilot-final/sources/`. It extends the Phase 2 schema and Phase 3 draft conventions with original SHA-256, physical page, extraction method, reviewer and adjudication fields. The scan is labeled as an OCR candidate. Its evaluation text is synthetic source text. Categories cover exact, paraphrased, numerical, multi-passage, multi-document, cross-language, unanswerable and conflict cases.

1. Verify document permission, original fingerprint and physical page before reading candidate annotations. Record OCR extraction separately from the original human transcription.
2. Have two reviewers independently mark answerability, expected answer, evidence-group requirements and exact page quotations. Include evidence of both positions on conflicts and mark unsupported portions of partial answers.
3. Score each emitted claim against its supplied excerpts as supported, contradicted, or insufficient. Record quotation and quantity checks separately from semantic support. On viewer review, record whether the original loads and the highlighted span covers the expected text.
4. Adjudicate disagreements and freeze a versioned evaluation split before comparing methods. Keep reviewed final questions out of retrieval tuning. Keep automated drafts marked `draft` until reviewed. Add authorized real course PDFs, technical documents and scans before drawing generalization conclusions.

## Evaluation and results

The comparator combined the 38 pilot drafts and ten existing synthetic questions over 24 page passages. It used the actual V3 Control checkpoint, L0 and L1 BM25 indexes, and the Phase 2 experimental RRF weights. It measured macro relevant evidence-group coverage by category and cutoff. Unanswerable cases have no gold groups and are excluded from recall denominators. There are no human judgments or held-out mMARCO inputs. [Machine-readable evaluation](reports/phase4/pilot-final/retrieval.json)

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Recall@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 L0 | 50.0% | 90.0% | 95.0% | 97.5% | 97.5% |
| BM25 L1 | 50.0% | 90.0% | 95.0% | 97.5% | 97.5% |
| V3 Control | 33.75% | 65.0% | 72.5% | 85.0% | 100% |
| Experimental RRF | 50.0% | 90.0% | 95.0% | 100% | 100% |

The scripted claim provider reached 100% claim citation coverage, 97.37% citation precision among cited answers and 92.50% evidence-group citation completeness. All emitted citation identifiers resolved to supplied text and page metadata. Abstention precision was 88.89%, and abstention recall on unsupported questions was 100%. The false abstention was an answerable retrieval miss. The original Spark smoke plus focused tests supply page-level and highlighting checks. Human agreement, semantic unsupported-claim rate, collection-wide highlight accuracy and generalization remain unmeasured.

### Real HTTP smoke and latency

The final smoke used disposable authenticated accounts and a synthetic two-page PDF over loopback HTTP with Ollama 0.35.1 and `qwen2.5:3b`. It returned **“Spark Structured Streaming traite les données en temps réel. [S1]”** and resolved S1 to page 2 of the original generation. The original matched uploaded bytes. The raster response indicated a chunk highlight, and a second user received 404 for both original and preview. The project budget question returned `insufficient_evidence` and no claims or citations. [Final HTTP run](reports/phase4/ollama-http-final.json)

| Same supported query | Answer total | Generation | Retrieval | Context | Citation validation | Optional support check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm, support checks off | 5736.925 ms | 5735.510 ms | 0.109 ms | 0.106 ms | 0.150 ms | — |
| Warm, support checks on | 5646.252 ms | 5644.487 ms | 0.114 ms | 0.109 ms | 0.127 ms | 0.106 ms |

The unsupported request took 4954.019 ms. Source preview and verified original loading took 176.324 ms and 25.192 ms respectively over loopback. An earlier supported request with 4.106 s reported Ollama load took 18.832 s total. The two warm readings are individual observations and the difference in generation time is run-to-run variation. The measured checker overhead was small. It stays opt-in because there is no adjudicated accuracy estimate. The browser automation inventory was empty, so verification consists of real HTTP, backend tests and React component tests. [Earlier HTTP run](reports/phase4/ollama-http.json)

## Automated tests and security

The backend suite reported **131 passed, six optional MongoDB tests skipped**. The frontend reported **18 passed**, and TypeScript, ESLint and the production build passed. The new tests cover structured claim failures, multiple citations, partial answers, exact quotes, date and quantity warnings, native multiline geometry, repeated text fallback, original and preview delivery, OCR image previews, legacy fallback, failed and staged publication, malicious filenames, cross-user document and generation combinations, stale workspace headers, session invalidation, and viewer blob cleanup. The Phase 3 regression baseline was 118 backend and 15 frontend passes. Live Atlas and real MongoDB storage remain deployment verification gates.

## Files

| Area | Files |
| --- | --- |
| Claim pipeline | `src/document_agent/answering.py`, `evidence.py`, `grounding.py`, `llm.py`, new `verification.py` |
| Source flow | `src/document_agent/api.py`, `indexing.py`, new `sources.py`, `.env.example` |
| Frontend | `frontend/src/api.ts`, `pages/research.tsx`, new `components/source-viewer.tsx`, `styles.css`, `workspace.test.tsx` |
| Verification and evaluation | `tests/test_explainable_rag.py`, `scripts/smoke_rag_phase4.py`, `scripts/evaluate_rag_phase4.py`, and `reports/phase4/` |

Git still has an unborn HEAD and no tracked baseline. No commit or prior experimental artifact was changed. An initial pilot export directory lacks retrieval results because the first harness call used the wrong cache method. Use `pilot-final` for the completed dataset and comparison.

## Installation, startup and reproduction

Use the existing project environment and installed Ollama model. There are no Phase 4 dependency additions. For a fresh checkout, use the environment instructions in the [Phase 3 report](PHASE_3_RAG_GENERATION.md). With local Ollama running, start the backend from the repository root:

```powershell
ollama list
$env:LLM_PROVIDER = 'ollama'
$env:LLM_MODEL = 'qwen2.5:3b'
.venv\Scripts\python.exe -m scripts.start_local_backend --port 8001 --frontend-port 5173
```

In a separate terminal:

```powershell
Set-Location frontend
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Open `http://localhost:5173` and choose **Réponse IA** in **Recherche** after uploading a document. For a reproducible local run, use fresh output paths:

```powershell
$env:AGENT_BACKEND = 'local'
$env:PFA_PHASE1C_MONGO = '0'
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m scripts.smoke_rag_phase4 --output reports/phase4/http-reproduction.json
.venv\Scripts\python.exe -m scripts.evaluate_rag_phase4 --directory reports/phase4/pilot-reproduction
Set-Location frontend
npm.cmd run test
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run build
```

## Remaining limits and recommended Phase 5

Complete human annotation on authorized real documents and measure claim support, source accuracy and OCR performance before adjusting models. Establish paired end-to-end latency and resource baselines for the existing V3 and Qwen components. Measure prompt and evidence budget changes on development questions, then consider quantization or smaller-model candidates against a frozen adjudicated set. Keep BM25 and the current neural models as controls. Verify MongoDB source-volume deployment and separately authorize live Atlas checks. Plan storage quotas and safe orphan reconciliation before production rollout.
