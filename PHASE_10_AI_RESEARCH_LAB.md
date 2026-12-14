# Phase 10 · AI research laboratory and evaluation readiness

## 1. Summary and baseline

DocuMind adds a research laboratory, an owner-scoped review ledger and process-local observability. The existing document library, conversational assistant, source viewer, immutable generations, V3 embeddings, BM25 L0 and local Qwen2.5 3B remain the serving baseline. No training, external model download, held-out file access or Atlas verification was part of this phase.

## 2. Historical registry and model comparison

The laboratory projects allowlisted fields from the Phase 1A historical validation, Phase 6B D100 and Phase 6C compact comparisons, Phase 7 continuation evaluations, Phase 8 development and scripted synthetic RAG, and Phase 9 extraction and HTTP verification. The sources are chosen on the server. Files are size-bounded, projected server-side, validated for known fingerprints and finite numeric metrics, and cached by modification stamp. Missing and corrupt files report unavailable. Private prompts, qualitative record examples, raw vector dumps, arbitrary report files and checkpoint filesystem paths are excluded.

The React page displays individual model and seed rows, parameter count, checkpoint and tokenizer identities, Recall@1/3/5/10, MRR@10, nDCG@10, context cap, embedding dimensions, passage throughput, query timing and corpus type where available. The allowlisted chart endpoint displays actual Phase 6 training plots and the Phase 8 quality-latency comparison. The two V7 dimensions coincide, while their space fingerprints differ. Serving model selection remains outside the laboratory.

Existing replacement-development evidence includes 29.57% Recall@5 for V3, 42.40% for the V7 BiGRU candidate, 44.25% for the seed-44 full Transformer and 47.52% for the V7 compact candidate. The fixed L1 + compact hybrid reached 87.69%, compared with 85.89% for BM25 L0. These are historical development scores. The Phase 9 advanced design reached 100% evidence Recall@5 on its synthetic fixture. These figures appear in separate corpus groups.

## 3. Access and comparison

Access requires a valid session, `AGENT_RESEARCH_ENABLED=1` and the authenticated server-assigned UUID in `AGENT_RESEARCH_USER_IDS`. Email and client input cannot grant access. The standard CSRF middleware guards mutations and private responses use no-store. The laboratory opens as a separate React route. Access-denied sessions receive no artifact contents.

Interactive comparison captures one owned document generation. It executes L0, L1, V3 dense, two V7 dense branches, fixed L1 plus compact (.85 lexical weight) and adaptive compact. It reports ranked sources, compatible chunk counts, timing, executed encoder and fallback. A single per-process comparison slot, maximum 2,000 document chunks and maximum ten displayed candidates bound the work. Ordinary questions do not display relevance metrics. A same-generation, adjudicated development case can supply binary relevance, evidence groups and page labels for scoring. Relevance metrics include Recall@1/3/5/10, MRR@10, nDCG@10, evidence-group recall and relevant-page recall. The final split is excluded from interactive scoring.

## 4. Human review and freeze

The owner can select grounded passages or enter an unsupported question, record expected answer criteria and preserve the original draft. An exact excerpt is checked against the published chunk. Each evidence anchor records the source fingerprint, generation, page, chunk, evidence group and character offset. A human review append records accept, reject or correction, confidence, note, account UUID and adjudication. These are explicitly submitted decisions. No model result is converted into a reviewed label.

Development and final collections use separate split labels and reject reuse of a question fingerprint or evidenced document fingerprint across splits in the same ledger. Freeze requires that every case has a non-rejected adjudication. It seals the protocol, timestamp and canonical SHA-256. A new version explicitly links to the frozen predecessor and requires new reviews. The entire owner ledger updates by compare-and-swap, including the cross-split check. Limits are 12 collections, 24 cases per collection, 6 evidence anchors per case and 6 review events per case.

This workflow is owner-private. An adjudication checkbox records a human assertion and does not establish independent review, rights to materials or external dataset lineage by itself. A final case requires a pinned document scope, including when its expected outcome is abstention. The final real collection remains unfrozen and unscored. [Phase 9 review schema](reports/phase9/human-review.json)

## 5. OCR and RAG evaluation

The OCR worksheet accepts an independently supplied transcription and an authorized PDF page. It compares native text, a selective OCR raster, contrast OCR and the stored advanced extraction where present. It returns CER, WER, numerical token recall, accented-character recall, page coverage and measured duration. Normalization is NFC, casefold and collapsed whitespace. An absent numerical or accent denominator yields null. The original viewer remains available. On the textless synthetic scan, native extraction yielded CER/WER 1.00, and both OCR presets and the advanced index yielded 0.00. [Laboratory API verification](reports/phase10/laboratory-smoke.json)

Scripted RAG citation coverage, precision, completeness, abstention and retrieval rounds are projected from the Phase 8 synthetic evaluation. Real Ollama smoke runs are labeled as such. A citation ID check establishes provenance and does not establish factual correctness. No new human-judged answer correctness, claim-support rate or independent ranking result was produced. D100 original held-out exclusion remains unverified. The original independent file was not accessed.

## 6. Observability

Runtime status reports FastAPI, configured storage, bounded MongoDB ping where applicable, cached Ollama model health, registered encoder file availability and Indra state. Encoder and OCR model loads are not triggered by status requests. A process-local registry uses at most 256 timing samples per allowlisted stage and stores counts by safe outcome. The panel includes active operations, failures, cancellations, p50 and p95. Instrumented stages include upload, extraction, OCR, chunking, indexing embeddings, publication, comparison, reindexing, conversation jobs, reformulation, evidence recovery, LLM generation and citation validation. Measurements reset on restart and record no prompt, document text, user ID or token.

## 7. Bounded workload and real HTTP verification

The workload used one small native PDF, a 12-page native PDF, an image-only PDF and a mixed seven-page PDF. It reindexed the mixed PDF, measured eight warm HTTP requests per retrieval mode, then started an upload and an answer concurrently. Native uploads took 3.21 s cold and 0.194 s warm on this run. The scanned upload took 3.45 s and the mixed upload 0.647 s. Compact reindexing published 24 vectors in 1.36 s. The concurrent upload returned HTTP 200 in 0.163 s and the grounded answer returned HTTP 200 in 22.37 s.

| Measured HTTP mode | p50 | p95 | Scope |
|---|---:|---:|---|
| BM25 L0 | 20.13 ms | 21.61 ms | All four owned documents |
| Experimental hybrid | 40.32 ms | 45.78 ms | Mixed PDF |
| Adaptive | 29.42 ms | 34.11 ms | Mixed PDF, routing used lexical retrieval |

These latency samples use different scopes where shown and are not promotion evidence. Sampled backend working set ended at 715 MB, and its CPU time advanced by 15.66 seconds during the workload. Ollama runs in a separate process and its CPU time is outside that total. [Workload artifact](reports/phase10/workload.json)

## 8. Database, browser and scientific limits

The disposable MongoDB 8.0.40 replica set is the existing loopback-only configuration. Nine real integration tests cover owner isolation, simultaneous review updates, frozen collection integrity, explicit versioning, and existing source and embedding behavior. No browser was exposed by the automation provider and the Chrome launch attempt reported unavailable. The French manual guide describes the browser actions. No application screenshots are available. Independent authorized documents and real adjudication remain pending.

The backend suite passed 190 tests with the replica set enabled. The frontend passed 23 tests, TypeScript, ESLint and the production build. The real local document and conversation HTTP smoke tests passed 16 and 26 checks, respectively. An additional fast API harness with real cached OCR and embedding models passed 12 lab checks. Its synthetic review action is a workflow exercise and supplies no human evaluation labels. [Backend JUnit](reports/phase10/backend-junit.xml) · [Document HTTP](reports/phase10/ollama-document.json) · [Conversation HTTP](reports/phase10/ollama-conversation.json)

Keep the Phase 8 gates unchanged. Require at least a one-point evidence Recall@5 gain over L0 within twice its warm p95, or at most a half-point recall loss versus the fixed hybrid with a minimum 25% warm p95 reduction. Use paired uncertainty intervals, require no observed isolation or provenance regression and make deployment a separate decision.

## 9. Files

- Backend in `src/document_agent/research_artifacts.py`, `research_lab.py`, `research_reviews.py`, `observability.py`, `evaluation_metrics.py`, `retrieval.py`, `api.py`, `indexing.py`, `document_intelligence.py`, `answering.py`, `conversations.py`, `embedding_sets.py` and `workspace_records.py`.
- Frontend in `frontend/src/pages/laboratory.tsx`, `app.tsx`, `api.ts`, `styles.css` and `workspace.test.tsx`.
- Evaluations and tests in `scripts/benchmark_phase10.py`, `scripts/smoke_lab_phase10.py`, `scripts/evaluate_phase9.py`, `tests/test_phase10.py` and `tests/integration/test_mongo_storage.py`.
- Evidence in `reports/phase10/` and the [French demonstration guide](PFA_DEMONSTRATION_GUIDE.md).

## 10. Reproduction

Use separate terminals. First start local Ollama.

```powershell
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

Start the backend from the repository root. Omit the research variables for an ordinary workspace.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:LLM_PROVIDER = 'ollama'
$env:LLM_MODEL = 'qwen2.5:3b'
$env:AGENT_RESEARCH_ENABLED = '1'
$env:AGENT_RESEARCH_USER_IDS = '<UUID returned by authenticated GET /api/auth/me>'
.venv\Scripts\python.exe -m scripts.start_local_backend --port 8001 --frontend-port 5173 --data-directory data/app/phase10-demo
```

```powershell
Set-Location frontend
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Start a separate backend for the HTTP evaluations with `--port 18021 --frontend-port 15180 --data-directory data/app/phase10-http`. Set the same offline and Ollama variables.

```powershell
.venv\Scripts\python.exe -m scripts.benchmark_phase10 --output reports/phase10/workload-reproduction.json
.venv\Scripts\python.exe -m scripts.smoke_lab_phase10 --output reports/phase10/laboratory-reproduction.json
.venv\Scripts\python.exe -m scripts.smoke_phase9 --url http://127.0.0.1:18021 --origin http://localhost:15180 --output reports/phase10/ollama-document-reproduction.json
.venv\Scripts\python.exe -m scripts.smoke_phase8 --url http://127.0.0.1:18021 --origin http://localhost:15180 --output reports/phase10/ollama-conversation-reproduction.json
```

Pass the backend PID with `--pid` to record process samples. The pinned historical metric computations remain reproducible through the scripts described in their phase reports.

```powershell
docker --host npipe:////./pipe/dockerDesktopLinuxEngine compose -f compose.phase1c.yml up -d --wait
$env:AGENT_BACKEND = 'local'
$env:PFA_PHASE1C_MONGO = '1'
.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase10/backend-junit.xml
Set-Location frontend
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
```

## 11. Recommended Phase 11

Verify the browser demonstration with disposable accounts, collect authorized real documents and independent human reviews, and freeze the final evaluation protocol before deploying a model-selection change. Add sustained workload tests and a multi-worker metrics boundary only after representative local results justify them.
