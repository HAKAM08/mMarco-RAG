# Phase 8 · Adaptive retrieval and the conversational workspace

## 1. Executive summary

DocuMind integrates the supervised V7 BiGRU and compact Transformer as experimental encoders and exposes the full V6 Transformer as a research reference. BM25 L0 remains the default. Qwen2.5 3B remains the default local generator. The strongest measured development hybrid used L1 with the compact Transformer and 0.85 lexical weight. The adaptive L0 policy achieved a much smaller difference over L0, so the experiment does not warrant promotion.

## 2. Starting architecture

The application already had authenticated FastAPI workspaces, optional local or MongoDB storage, PDF and OCR ingestion, immutable generations and publication receipts, V3 provenance, cached BM25, local and Atlas vector search, weighted hybrid ranking, structured evidence and claim validation, and a protected React source viewer. The original research page held transient turns in component state. Phase 8 retains that research page and adds a persistent assistant beside it.

```mermaid
flowchart LR
    UI[React workspace] --> API[Authenticated FastAPI]
    API --> Docs[Immutable document generations]
    API --> Threads[Private conversation records]
    API --> Retrieve[Shared retrieval service]
    Docs --> Retrieve
    Docs --> Index[Explicit reindex job]
    Index --> Registry[Allowlisted CPU model registry]
    Index --> Sets[Published embedding sets]
    Sets --> Retrieve
    Retrieve --> Answer[Evidence builder and claim validator]
    Answer --> Ollama[Local Qwen2.5 3B]
    Answer --> Threads
    Threads --> UI
    Docs --> Viewer[Protected original page viewer]
    Viewer --> UI
```

## 3. Model registration and verification

Each archive is pinned to SHA-256. The shared tokenizer is pinned to `613bbaef4682ee7a6c25e90953ee6dddb260694bc3a932b333625f2388ecc2bd`. All four use a 192-token cap and normalized 128-dimensional vectors. The registry loads trusted research archives on CPU with `weights_only=True`, checks the saved manifest and loads only the state dictionary into the encoder. Research training state is discarded on load and is absent from the retained inference object. The cache keeps one research model alongside the existing V3 instance. Only server-defined model identifiers are selectable.

| Model | Parameters | Archive SHA-256 | Embedding-space identity |
|---|---:|---|---|
| V3 Control | 578,432 | `4392d79c9f93997313bc5c3a7f17a6492f5be41dfc106f2981a18caf8372182a` | `dcaba3359a50e93e9b55b3ef7106cc57575ccd0e13a3ca2ce607918c13f5b880` |
| V7 BiGRU | 578,432 | `698dedc62ef553e0b3aff0a613ca101f92d64b0b48cccb9c4819616af6f18d28` | `d467dd5e5ebe0e7153cc8b41c940fdb53e74b5c6c5515f26429988c8da426ff2` |
| V7 compact Transformer | 599,552 | `4728b5d15906031a83df24595b29c593b1cde5679ae7d883c745a90504099e07` | `dfa36e103c777ab7130d044b2b80185e6255b759656529dc9c47d0ebc40edda4` |
| V6 full Transformer | 1,330,048 | `57b2e39ec6995a336bc72ec36cda1256fa4975dfbe2e6a267d7e113906a1264c` | `321ce5897ab07ad96384a7734e3178a6941412470900cc35d33386f226b6724e` |

The V7 BiGRU and compact Transformer weight fingerprints are `49e3be72dbdafbe735a6a8f565280956b5397ecb97c8db929f3ffdc360e34a30` and `cfdac9512e3bd2370fc19efe85fef77a7e2d7e9369f1b714911fd4519bb3bccc`. The V6 reference weight fingerprint is `792ef1d771f128e1e90b34fdda43f40f30aa03bfcf87bbddb1c915db1a2289a6`. The compact architecture has two layers, width 64, four heads and FFN width 128. Both V7 control endpoints recorded zero distillation weight. CPU inference succeeded for all four models.

## 4. Multi-space embedding storage

An embedding-set record keys an owner, document, generation and embedding space. It holds the exact manifest, creation and update timestamps, job ID, coverage, state and a map of vectors keyed by immutable chunk ID. The existing local atomic JSON writer and MongoDB majority-write collection provide separate sidecar storage. Publication replaces the whole record with a compare-and-swap operation after the last batch. Retrieval reads the scoped embedding records together, joins by generation and chunk and validates the manifest, dimensionality and norm before scoring. Local sidecar reads share the writer lock to avoid the Windows file-sharing race observed during polling.

## 5. Reindexing and cancellation

An authenticated user requests one model for one document. The backend captures the active generation and limits a job to 2,000 chunks and 32 chunks per batch. One job per process holds the reindex slot. The status endpoint exposes progress. Cancellation changes the record revision, which prevents an outstanding batch from publishing. A failed or interrupted job remains non-searchable and a fresh request can retry it. When a new document generation replaces the active one, the earlier experimental set stays with the earlier generation. The job never rewrites original bytes, extracted text, page positions, OCR metadata, V3 vectors or citation identities.

## 6. Fixed retrieval benchmarks

The benchmark reopens only the pinned replacement-development split and the Phase 3/4 synthetic fixture. It measures actual ranked output and separately reports oracle candidate-union coverage. It compares L0 and L1, all three primary dense encoders, each lexical–V7 pairing with weights 0.5, 0.85 and 0.95, and lexical-first dense expansion. It uses depth 20 for each branch and RRF constant 10. The V4 reranker was outside the evaluated configurations for this phase.

| Replacement-development strategy | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 L0 | 64.36% | 81.08% | 85.89% | 89.24% | .7384 | .7756 |
| BM25 L1 | 65.52% | 82.60% | 86.82% | 90.69% | .7518 | .7893 |
| L0 + V7 BiGRU, .95 | 64.36% | 81.08% | 85.83% | 89.41% | .7388 | .7763 |
| L0 + V7 compact, .95 | 64.36% | 81.08% | 86.00% | 89.47% | .7388 | .7764 |
| L1 + V7 compact, .85 | 66.05% | 83.79% | 87.69% | 90.98% | .7578 | .7947 |
| Adaptive BiGRU | 64.36% | 81.08% | 85.89% | 89.35% | .7386 | .7760 |
| Adaptive compact | 64.36% | 81.08% | 85.94% | 89.29% | .7386 | .7758 |
| L0 and both dense branches | 64.36% | 81.08% | 85.89% | 89.41% | .7388 | .7763 |

Dense Recall@5 was 29.57% for V3, 42.40% for V7 BiGRU and 47.52% for V7 compact. The L1 and compact union captured 94.59% of labeled positives at depth 20 per branch. Its achieved RRF Recall@5 was 87.69%. See the complete [development results](reports/phase8/development.json), [synthetic results](reports/phase8/synthetic.json) and [comparison plot](reports/phase8/ranked-tradeoff.png).

## 7. Adaptive routing policy

L0 runs first. An exact signal with lexical hits, such as digits, a quoted expression or an uppercase abbreviation, keeps the answer on L0. Fewer than three results or fewer than 65% of query terms longer than three characters found across the first three hits triggers an attempt to expand with the selected space. Explicit research modes can use dense-only, hybrid or L1. Eligible expansions use 0.95 lexical weight. A missing compatible set or encoder failure falls back to L0. The API reports requested and effective mode, selected model, reason, depth, elapsed stages and fallback. Coverage is a heuristic.

## 8. Routing evaluation and promotion

The development fixture has 1,717 queries and 2,923 passages. The router expanded for 354 questions (20.62%). The observed reasons were lexical coverage for 1,330, low coverage for 353, an exact-term signal for 33 and few candidates for one. Warm median and p95 were 4.80 and 9.68 ms for L0, 5.63 and 11.05 ms for adaptive compact and 9.61 and 15.37 ms for running L0 and both V7 branches. Synthetic evidence-group Recall@5 was 95.0% with L0 and 97.5% with adaptive compact across the 48-question, 24-passage synthetic fixture. This fixture has draft evidence groups.

For a future frozen human-adjudicated final set, the proposed gate is either at least a 1 percentage-point lift in evidence-group Recall@5 over L0 with warm p95 at most 2× L0, or no more than a 0.5-point loss versus the chosen fixed hybrid with at least 25% lower warm p95. Use paired uncertainty intervals and require no observed isolation or citation-provenance regression. This gate was stated after examining development results and before any final-set construction or scoring. Scientific promotion remains a separate decision.

## 9. Query reformulation

Intent resolution uses one recent user question from the same scope. A deterministic contextual query handles recognized follow-up phrasing. Optional Ollama reformulation uses one structured response with a 500-character query, a separate 35-second budget, and checks for retained numbers, quoted text and uppercase identifiers. Failure falls back to the deterministic query or original question. The rewriter receives no retrieved evidence and cannot modify the document scope.

## 10. Answer state machine

```mermaid
sequenceDiagram
    participant UI as Workspace
    participant API as Private conversation API
    participant DS as Scoped document store
    participant LLM as Local Ollama
    UI->>API: Submit question with client submission ID
    API-->>UI: 202 and queued message
    API->>API: Resolve same-scope follow-up
    opt Explicit model-assisted rewrite
        API->>LLM: Request bounded standalone query
    end
    API->>DS: Capture authorized generation snapshot
    API->>DS: Run selected retrieval strategy
    opt Need more evidence or explicit expansion
        API->>DS: Search the same snapshot with L1
    end
    UI->>API: Poll message status
    API->>LLM: Generate structured claims from bounded evidence
    API->>API: Validate claims and source references
    UI->>API: Poll message status
    API-->>UI: Final validated result or controlled failure
```

## 11. Evidence sufficiency

Structural evidence scarcity or low lexical term coverage can trigger opt-in recovery. Recovery uses at most two retrieval rounds, one contextual retrieval query and at most 20 distinct candidates. The evidence builder applies the existing context and output budgets. The model can abstain and the claim validator rejects malformed or unknown references. The system has no calibrated semantic-confidence estimate.

## 12. Context boundaries

Only the prior user question from the same selected scope may inform intent. Assistant answers are excluded from documentary evidence. A changed scope prevents use of that prior question. Regeneration and expansion reuse captured published generations where available and exclude replacement generations. Historical citations continue to reference the original source route.

## 13. Conversation storage

Private conversations store a title, creation and update times, scope and ordered user and assistant records. An assistant record tracks its request, optional parent, stage, result, generation references, model and prompt metadata. Compare-and-swap protects appends and revisions. Duplicate submission IDs are idempotent per conversation. The per-conversation limit is 100 messages and list responses use the 100 newest conversations. Interrupted records become visible as interrupted after their deadline.

## 14. Detail levels

Concise asks for one or two direct claims and applies a maximum of two evidence passages and 256 output tokens in conversation mode. Detailed asks for distinct, supported explanations. Comprehensive asks for synthesis, qualifications and disagreements when the evidence warrants them. The application uses the existing configurable evidence and output budgets for the latter modes and the same claim-validation pipeline for all levels.

## 15. Expansion

The expansion request references an authorized assistant message. It creates a separate revision, keeps the original question and scope and prioritizes evidence that the parent did not cite. If there is no additional passage, it returns an explicit documentary limit. Claims that repeat the parent verbatim or cite only earlier evidence are removed. If the model abstains, a bounded extractive addendum can quote an exact new sentence that shares terms with both the question and the earlier evidence. The same citation validator checks the quoted sentence. The topical rule measures lexical overlap.

## 16. Progress and cancellation

The application polls persisted progress stages. It returns no raw generated tokens. The cancellation endpoint changes the message atomically; the worker checks it before later stages. An in-flight Ollama HTTP client cancels its request and closes the transport when it observes cancellation. An HTTP client closing its connection to the workspace does not cancel a durable turn, which can be reopened on reload. Server-side Ollama compute stop is not inferred from the application state. The turn has a 300-second deadline, and conversation Ollama calls are individually bounded.

## 17. React workspace

The French assistant adds discussion management, scope and detail controls, progress, stop, regenerate, copy, expansion and a right-side evidence summary. It reuses the exact-generation source viewer and authenticated API client. Advanced controls expose the experimental modes, model status and per-document reindexing. The transcript follows new content when the user is near the bottom. Answers use escaped text and structured claim references. A full Markdown renderer and rich tables or code blocks are outside the delivered interface.

## 18. Security and isolation

The new routes run under the existing session, workspace and CSRF middleware. Owner scope comes from the authenticated session. Status and model endpoints do not publish file paths or embedding arrays. Disposable two-account checks covered conversation lists and reads, revision actions, reindex and embedding access, original bytes and CSRF rejection. Provider prompts treat document content as untrusted data and have no tool or web access. Cross-worker resource limits and broader adversarial validation remain open.

## 19. Human review

The [review workflow](reports/phase8/review-workflow.json) references the Phase 4, 5B, 6C and 7 packets. It specifies categories, reviewer roles, labels, the exact evidence record and a development/final split. Real-document adjudication and final collection freezing await authorized documents and reviewers.

## 20. Controlled RAG assessment

The synthetic benchmark reuses label-aware scripted claims to compare fixed L0, fixed compact hybrid, adaptive compact and adaptive compact with recovery. All four had 100% claim citation coverage, valid citation identifiers and abstention on the scripted unsupported cases. Citation completeness was 92.5% for L0 and 95% for the three experimental designs. Recovery increased mean retrieval rounds from 1.00 to 1.71 with no measured citation-completeness gain. The scripted generator has access to expected labels by design. Contextual follow-up and real rewriting are exercised separately over HTTP.

## 21. Local Ollama assessment

The [locked-sidecar HTTP verification](reports/phase8/ollama-http-locked-verification.json) passed all 26 checks. Two disposable users exercised real authentication, V7 indexing and fallback, retained PDF bytes, exact-page previews, conversation persistence, duplicate submission, cross-account access errors and CSRF. The concise question, reformulated detailed follow-up and expansion took 5.57 s, 12.96 s and 13.95 s including polling. The follow-up recovered the last checkpoint offset. Expansion used the exact quotation fallback and validated a source reference on a new page. A structurally unsupported question abstained. Cancellation was requested while the turn reported generation and the final persisted record contained no answer.

The exploratory reports preserve cases where Qwen abstained on a relevant expansion or rejected a near-domain unsupported question with an invalid generated response. The final fixture has an explicitly related expansion passage. The 26 checks establish the local application workflow on that fixture.

## 22. Browser verification

Both the in-app browser and Chrome were unavailable through the connected browser tool. There are no browser screenshots or browser-level claims. React tests use jsdom and the local smoke tests use real loopback HTTP.

## 23. CPU and memory

The development JSON records cold load plus first-query time, throughput, warm retrieval times and Windows process peak working set. It retains the score-bank calculation and ranking approach shared across comparisons. The workstation showed around 300 MB working set for the backend and 2.24 GB for the running Ollama inference process, with an observed peak around 2.30 GB for that process. The development benchmark peaked near 441 MB. These are process values from the run, with concurrent testing present. They do not isolate a model’s independent memory overhead or establish a load-service limit.

## 24. Regression and database verification

The backend regression run passed 170 tests with 6 optional MongoDB skips. All 19 frontend tests, TypeScript checking, ESLint and the production build passed. Vite reported a JavaScript chunk above 500 kB (509.95 kB). The optional MongoDB tests require a disposable local database. Docker’s local Linux engine pipe was unavailable and no local `mongod` was discovered. Live Atlas was outside the authorized test scope.

## 25. API contracts

| Method and path | Behavior |
|---|---|
| `GET /retrieval/models`, `GET /retrieval/capabilities` | Authenticated model manifests and supported modes |
| `POST /documents/{id}/embeddings/reindex` | Queues one model selected in the body |
| `GET /documents/{id}/embeddings/status` | Active-generation status per model |
| `POST /documents/{id}/embeddings/cancel` | Cancels a running set for the selected model |
| `GET /conversations`, `POST /conversations` | List or create private conversations |
| `GET`, `PATCH`, `DELETE /conversations/{id}` | Read, rename or delete a private conversation |
| `POST /conversations/{id}/messages` | Accept a bounded question and submission ID |
| `POST /conversations/{id}/messages/{message_id}/{action}` | Regenerate, expand or cancel an assistant turn |
| `POST /answer`, `POST /search` | Existing synchronous endpoints with optional research modes |

## 26. Installation and startup

The local adapters use the existing project dependencies. Use the repository checkpoint files and the already installed Qwen model.

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements_document_agent.txt
.venv\Scripts\python.exe -m pip install torch tokenizers numpy matplotlib pytest pillow
Set-Location frontend
npm.cmd ci
```

Start Ollama in one terminal and the backend from the repository root in another.

```powershell
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

```powershell
$env:LLM_PROVIDER = 'ollama'
$env:LLM_MODEL = 'qwen2.5:3b'
$env:LLM_BASE_URL = 'http://127.0.0.1:11434'
.venv\Scripts\python.exe -m scripts.start_local_backend --port 8001 --frontend-port 5173
```

```powershell
Set-Location frontend
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

## 27. Reindexing and evaluation reproduction

Open `http://localhost:5173/recherche`, choose **Assistant conversationnel**, select a document, enable experimental search and choose **Indexer ce document**. The equivalent authenticated API body is `{"model":"v7-bigru"}` at the per-document route above, with the CSRF header and the session cookie.

```powershell
$phase8Api = 'http://127.0.0.1:8001'
$phase8Headers = @{ Origin = 'http://localhost:5173' }
$phase8Csrf = Invoke-RestMethod "$phase8Api/auth/csrf" -Headers $phase8Headers -SessionVariable phase8Session
$phase8Headers['X-CSRF-Token'] = $phase8Csrf.csrf_token
$phase8Credential = Get-Credential -Message 'DocuMind account for one-document reindexing'
$phase8Login = @{ email = $phase8Credential.UserName; password = $phase8Credential.GetNetworkCredential().Password }
Invoke-RestMethod "$phase8Api/auth/login" -Method Post -WebSession $phase8Session -Headers $phase8Headers -ContentType 'application/json' -Body ($phase8Login | ConvertTo-Json)
$phase8Document = Read-Host 'Authorized document ID'
Invoke-RestMethod "$phase8Api/documents/$phase8Document/embeddings/reindex" -Method Post -WebSession $phase8Session -Headers $phase8Headers -ContentType 'application/json' -Body '{"model":"v7-bigru"}'
Invoke-RestMethod "$phase8Api/documents/$phase8Document/embeddings/status" -WebSession $phase8Session -Headers $phase8Headers
```

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.venv\Scripts\python.exe -m scripts.evaluate_phase8 --fixture development --output reports/phase8/development.json
.venv\Scripts\python.exe -m scripts.evaluate_phase8 --fixture synthetic --output reports/phase8/synthetic.json
.venv\Scripts\python.exe -m scripts.plot_phase8 --directory reports/phase8
$env:AGENT_BACKEND = 'local'
.venv\Scripts\python.exe -m pytest -q
```

Start a disposable backend, then issue the smoke test in a second terminal.

```powershell
.venv\Scripts\python.exe -m scripts.start_local_backend --port 18008 --frontend-port 15178 --data-directory data/app/phase8-smoke
.venv\Scripts\python.exe -m scripts.smoke_phase8 --url http://127.0.0.1:18008 --origin http://localhost:15178 --output reports/phase8/http-reproduction.json
```

```powershell
Set-Location frontend
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
```

## 28. Files

- Model and retrieval services in `src/document_agent/model_registry.py`, `embedding_sets.py`, `workspace_records.py`, `research_routing.py`, `retrieval.py` and `store.py`.
- Conversation and generation integration in `src/document_agent/conversations.py`, `answering.py`, `llm.py` and `api.py`.
- Workspace integration in `frontend/src/pages/conversation.tsx`, `pages/research.tsx`, `api.ts` and `styles.css`.
- Verification in `tests/test_phase8.py`, `frontend/src/workspace.test.tsx`, `scripts/evaluate_phase8.py`, `scripts/smoke_phase8.py` and `scripts/plot_phase8.py`.
- Results and reviewer workflow in `reports/phase8/`. The disposable HTTP workspace created during exploratory verification is excluded from Git.

## 29. Remaining limitations

Human-adjudicated quality, independent final promotion evidence, browser screenshots, dedicated concurrency load profiles and isolated MongoDB runs are pending. Reformulation handles one query without decomposition. Recovery is bounded and rule-based. The application uses local ranking for experimental sidecars. The optional adapter still needs replica-set validation and quota testing before wider deployment.

## 30. Recommended Phase 9

Freeze a newly adjudicated authorized collection before evaluating promotion. Prioritize real PDF/OCR quality, timed browser verification and a disposable MongoDB run. Set latency and evidence-coverage criteria ahead of the final measurement and retain the default until a separate promotion decision.
