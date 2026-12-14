# Phase 3 — Local RAG and grounded answer generation

## Completion

Implementation and real local smoke verification are complete. The authenticated React research workspace can search passages or request a French answer with citations. A native two-page synthetic PDF went through ingestion, the active custom encoder, local storage, cached BM25, Ollama and backend citation validation. The model answered the supported question from page 2 and abstained on a related budget question that had no support in the PDF.

## Starting architecture and scientific lineage

The implementation builds on the [project audit](PROJECT_AUDIT.md), [retrieval baseline](PHASE_1A_RETRIEVAL_BASELINE.md), [storage guarantees](PHASE_1B_STORAGE_RELIABILITY.md), [database integration](PHASE_1C_DATABASE_INTEGRATION.md), [advanced retrieval experiments](PHASE_2_ADVANCED_RETRIEVAL.md), and [private workspaces](PHASE_2_5_AUTHENTICATION.md).

| Component | Phase 3 role |
| --- | --- |
| Custom 8,000-token byte-level BPE and BiGRUEncoderV2 | Team-trained embedding stack. The active V3 Control checkpoint is `checkpoints/v3/control_best.pt`. It has 578,432 trainable parameters, a 192-token input cap and normalized 128-dimensional vectors. |
| Cached original BM25 | Default passage retriever for search and answers. Phase 2 measured 86.67% Recall@5 on the original pool and 83.31% on the supplementary pool. Its median was 26.37 ms on preloaded data and 263.67 ms including local JSON acquisition. |
| V3 Control dense retrieval and weighted RRF | Original V3 Control Recall@5 was 29.00%. Best original-pool hybrid Recall@5 was 86.67%. French contraction expansion L1 reached 86.46% on the supplementary pool. Hybrid remains experimental and requires opt-in. |
| Indra OCR | External pretrained OCR for scans and images, with indexed passages flowing through the existing ingestion service. |
| Qwen2.5 through Ollama | Separate external pretrained generative component. The team integrates the runtime and authors retrieval, prompting and validation. |
| JSON and MongoDB | Existing owner-scoped storage, active-generation visibility and compatibility manifests. Phase 3 verification used isolated local JSON. |

No training, fine-tuning, historical report changes, held-out access, live Atlas connections or live index operations occurred. The ranking algorithms and cache rules stayed the same. Targeted parity, fallback, scope, dense compatibility and generation regression tests were used in place of rerunning the historical active-only benchmark.

## Hardware and runtime

| Resource | Observed |
| --- | --- |
| CPU | Intel Core i7-4770HQ at 2.20 GHz, 4 physical cores and 8 logical processors |
| RAM | 15.88 GiB usable. Approximately 2.87 GiB available at initial audit and 5.66 GiB at a later snapshot. |
| Disk | Approximately 56.4 GiB free at the initial audit |
| Python | Existing `.venv` with Python 3.11.9, PyTorch 2.15.0+cpu and HTTPX 0.28.1 |
| Ollama | Installed and serving on loopback, version 0.35.1 |
| Installed models | `qwen2.5:3b`, `qwen2.5:0.5b`, `llama3.2:1b`, `llama3.2:3b`, `tinyllama:latest`, `nomic-embed-text:latest` |
| Selected model | `qwen2.5:3b`, digest prefix `357c53fb659c`, Q4_K_M, 1.9 GB on disk. Ollama reported about 2.2 GB loaded at context 4096 and 100% CPU. |

The 3B model was already installed and supports French and structured responses. The 0.5B tag is a lower-memory option whose answer quality was untested in this phase. No software, models or documents were downloaded. HTTPX was already declared by the project. The existing `.env` specifies MongoDB and was left untouched. The local startup script and test harnesses explicitly select local storage. [Ollama model card](https://ollama.com/library/qwen2.5:3b)

## Architecture

```mermaid
flowchart LR
    UI["React research workspace"] --> API["FastAPI session and CSRF middleware"]
    API --> INGEST["Native PDF or Indra OCR"]
    INGEST --> E["Custom BPE and V3 Control"]
    E --> STORE["Owner-scoped JSON or MongoDB generations"]
    API --> SEARCH["POST /search"]
    API --> ANSWER["POST /answer"]
    SEARCH --> RET["Shared retrieval service"]
    ANSWER --> RET
    STORE --> RET
    RET --> MODES["Cached BM25, local vector, Atlas with fallback, experimental RRF"]
    MODES --> PASSAGES["Ranked passages and retrieval metadata"]
    PASSAGES --> UI
    MODES --> CONTEXT["Bounded evidence from the captured snapshot"]
    CONTEXT --> PROMPT["Versioned French prompt"]
    CONTEXT --> STOP["Deterministic no-evidence result"]
    PROMPT --> LLM["Loopback Ollama or injected test provider"]
    LLM --> VALIDATE["Structured output and citation resolution"]
    VALIDATE --> UI
    STOP --> UI
```

## Provider and retrieval

The provider interface exposes identity, health, settings and generation. The Ollama implementation checks installed local model tags through `GET /api/tags` and submits non-streaming JSON-schema requests to `POST /api/chat`. Its HTTP connection timeout defaults to 2 seconds and its read timeout to 180 seconds. The default temperature is 0.1. The application admits one generation per process and returns an immediate busy result when that slot is occupied. Sync FastAPI routes run off the event loop. Deploy a single API worker for a single CPU concurrency slot. Streaming is deferred. [Ollama chat API](https://docs.ollama.com/api/chat) · [Ollama model listing API](https://docs.ollama.com/api/tags)

`/search` and `/answer` call the same retrieval implementation and use the existing owner and optional document scope. Retrieval reads one chunk snapshot. Hybrid uses its lexical and compatible dense subsets. Atlas compares returned physical IDs with the compatible snapshot and retains scoped exhaustive fallback when coverage or index readiness fails. Registered manifests, vector validation and stable tie rules remain in use. Lexical retrieval still handles eligible legacy rows at the store level. The authenticated workspace continues to exclude unowned records. Search preserves its existing wire shape and optional hybrid explanations.

## Context and prompt

Answer requests default to 10 retrieval candidates and accept 1–20. The builder keeps ranking order, normalizes case and whitespace for exact-content deduplication, and selects up to five passages by default. Across identical copies, the highest-ranked passage supplies the citation identity. The evidence budget defaults to 2,400 estimated tokens within a 4,096-token runtime window, with 384 tokens reserved for output. The UTF-8 byte count covers the serialized question, evidence and system instructions, with an additional 256-token chat-template allowance. This is a conservative estimate for the selected BPE model. It does not provide exact counts for every model or template. Provider-reported overflow and truncated output yield operational errors.

The builder preserves document, generation, chunk, filename, page and extraction method. It only truncates passage text, keeps identifiers intact and records truncated and omitted candidate ranks. It rejects mixed generations for one document. Prompt version `fr-grounded-v2` separates trusted instructions from JSON-serialized question and evidence. Literal angle-bracket chat delimiters are escaped in the serialized payload. Instructions require French, inline evidence markers, concise support-only answers, explicit limitations for partially supported questions, and attribution when sources conflict.

## Citation integrity and abstention

Ollama returns a JSON object with one `answer` string. Each inline marker must match a supplied `[S1]`-style identifier. The validator rejects unknown identifiers, malformed marker syntax, extra output fields and markup delimiters. Repeated references produce one source card. The server populates citations from the exact evidence excerpt and its captured metadata, including its original generation when a replacement occurs during generation.

The empty workspace or a snapshot with no searchable rows yields `no_eligible_documents`. Empty ranks or unusable evidence yield deterministic `insufficient_evidence` without generation. With context present, an empty model answer yields `insufficient_evidence` and reason `model_abstained`. The wording refers to the passages examined. Retrieval scores are ranking signals. Identifier validation establishes source identity. Claim-level support, contradictory evidence handling and omissions still require semantic review.

## API and frontend

| Endpoint | Access and behavior |
| --- | --- |
| `GET /health` | Public FastAPI liveness. |
| `GET /llm/health` | Authenticated runtime/model availability and provider identity. |
| `POST /search` | Authenticated, CSRF-protected passage retrieval. |
| `POST /answer` | Authenticated, CSRF-protected structured answer. |
| `GET /documents`, `GET /system/status`, `POST /documents/upload`, `POST /documents/upload-ocr`, `POST /ocr/preview` | Existing workspace features. OCR uses the `api_indra` entry point. |

After signing in, send the session cookie, the CSRF token obtained from `GET /auth/csrf` and the configured browser origin. On the Vite proxy the path is `/api/answer`. A direct authenticated backend request uses `/answer`.

```http
POST /answer
Content-Type: application/json
Origin: http://localhost:5173
X-CSRF-Token: <token>
Cookie: <session and CSRF cookies>

{"question":"Quel composant de Spark permet de traiter les données en temps réel ?","mode":"bm25","top_k":10}
```

The optional `document_id` scopes the request to one owned document. Questions accept 2–500 characters after trimming. Unknown request fields are rejected. Successful responses carry `answer_id`, `question`, `answer`, `status`, `reason`, `citations`, `retrieval`, `generation` and `timings`.

| HTTP | Answer status |
| --- | --- |
| 200 | `answered`, `insufficient_evidence`, `no_eligible_documents` |
| 503 | `generation_unavailable` for missing model, disabled provider, runtime connection failure or busy slot |
| 504 | `generation_failed` for a provider timeout |
| 502 | `generation_failed` for an upstream operational error or `invalid_generated_response` for invalid output |
| 401 / 403 / 404 / 422 | Existing authentication, CSRF, document scope and request validation errors |

The Research page adds an action selector, owned document scope and separate candidate-count defaults for search and answers. It shows a generation indicator, retrieval fallback reasons, requested and effective modes, and distinct outcomes for abstention, unavailability and failure. Numbered references open expandable excerpts with authoritative filenames, pages and OCR labels. Answer and excerpt text use React escaping. Original document bytes are not retained by the ingestion flow, so citations open excerpts.

## Initial evaluation

The controlled harness reused the [Phase 2 question schema](docs/document_domain_question.schema.json), [annotation columns](docs/document_domain_annotation_template.csv) and [synthetic fixture](tests/fixtures/document_domain_synthetic.json). The [draft set](tests/fixtures/document_domain_phase3_draft.json) adds technical and paraphrased questions, numerical answers, multiple passages and documents, conflict, partial support, OCR-derived metadata, scope and an embedded instruction. These annotations are synthetic drafts. The harness publishes known passages to isolated local storage and uses the authenticated endpoints. Fake responses are scripted from the labels and available evidence IDs. The scope tests also check a document belonging to a different account.

| Controlled provider metric | Result |
| --- | --- |
| Cases meeting expectations | 11 of 12, including rejection of an injected invalid citation and an unavailable runtime |
| Evidence-group Recall@10 | 87.5% macro over eight answerable questions |
| Citation group completeness | 87.5% macro over eight answerable questions, including the retrieval miss |
| Citation precision | 100% macro over answered cases with emitted citations. All emitted citations matched snapshot metadata and supplied excerpts. |
| Unsupported questions | 2 of 2 abstained, 0 of 2 falsely answered |
| Uninjected provider errors | 0 of 10 ordinary cases |
| Median answer service latency | 2.466 ms across ten ordinary cases, with a scripted provider |
| Mean context passages | 3.2 |

The numerical question about 17 archived records is answerable from the English source in the unchanged base fixture. Original BM25 found no matching indexed terms for the French question, so the pipeline abstained before invoking the provider. The harness records the miss and uses group coverage rather than assuming one matching page is sufficient. These fixtures verify pipeline behavior and reveal a lexical failure. They provide no human-adjudicated or model faithfulness measurements. [Controlled run](reports/phase3/controlled-final.json)

## Real local smoke and performance

The final non-resident model run used the real native PDF ingestion route and V3 Control vectors. For “Quel composant de Spark permet de traiter les données en temps réel ?”, the model returned **“Spark Structured Streaming [S1]”**. The server resolved S1 to page 2 of `spark-synthetique.pdf`, extraction method `pdf_text`, with the original chunk and generation IDs. The excerpt was “Spark Structured Streaming permet de traiter les données en temps réel.”

For “Quel est le budget annuel en euros du projet Spark ?”, BM25 returned two candidates and Qwen abstained. The server returned `insufficient_evidence`, reason `model_abstained` and zero citations.

| Question | Answer latency | Ollama request | Model load | Input / output tokens | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spark component, cold model | 16,791.740 ms | 16,780.640 ms | 5,654.051 ms | 290 / 13 | 8.794 |
| Spark budget, warm model | 3,909.040 ms | 3,906.826 ms | 8.091 ms | 286 / 5 | 10.223 |

The cold case measured 9.043 ms snapshot acquisition, 0.648 ms ranking, 0.168 ms context construction, 0.060 ms parsing and 0.665 ms citation validation. No timeout occurred in the two final requests. Different questions and output lengths limit the cold/warm comparison. A prior warm supported request took 7,855.431 ms end to end. The initial prompt version produced two invalid responses. The final prompt removed the duplicate structured reference list and uses a single inline reference representation. All runs are retained. [Final cold/warm run](reports/phase3/ollama-local-final.json) · [Earlier warm run](reports/phase3/ollama-smoke-v2.json) · [Initial rejected run](reports/phase3/ollama-smoke.json)

## Security and diagnostics

The provider accepts loopback HTTP origins only, disallows credentials and remote model tags, and disables proxy inheritance and redirects. The server uses an administrator-selected runtime and model. Run Ollama in local-only mode for deployment. The provider sends no tool definitions and rejects returned tool calls. Model results cannot invoke filesystems, databases, shells or network tools. The system prompt, serialization, output schema and citation checks reduce attack impact. A model could still follow malicious passage instructions and emit permitted text with a real source ID. The injected-document tests verify isolation, rejection and escaping with controlled providers.

Application diagnostics include a request ID, status, reason code, retrieval mode, passage counts and stage timings. Successful provider telemetry includes input/output counts, loading time and throughput when reported. Logs omit questions, excerpts, raw model outputs and credentials. LLM failures leave public liveness and ordinary search available.

## Automated verification

Local runs completed with **118 backend passes and six opt-in MongoDB tests skipped**, and **15 frontend passes**. Type checking, linting and the production frontend build passed. The supplied Phase 2 comparison was 69 backend and five frontend passes. The observed checkout already included Phase 2.5 tests and had 85 backend and 11 frontend tests before the new Phase 3 cases. Regression tests cover native PDF, OCR, BM25 parity, dense compatibility, fallback, generation publication and rollback. Neither live Atlas nor the independent held-out dataset was used.

Git has an unborn HEAD and an empty tracked index. The project files appear untracked, so a reliable tracked diff and historical tracked baseline are unavailable. No commit was created.

## Files

| Area | Files |
| --- | --- |
| Services | `src/document_agent/retrieval.py`, `llm.py`, `grounding.py`, `evidence.py`, `answering.py` |
| Existing backend | `src/document_agent/api.py`, `api_indra.py`, `store.py`, `.env.example` |
| React | `frontend/src/api.ts`, `pages/research.tsx`, `styles.css`, `workspace.test.tsx` |
| Evaluation and tests | `tests/test_rag_phase3.py`, `tests/fixtures/document_domain_phase3_draft.json`, `scripts/phase3_fake_provider.py`, `scripts/evaluate_rag_phase3.py`, `scripts/smoke_rag_phase3.py` |
| Report and artifacts | This report and the controlled and Ollama JSON runs in `reports/phase3/` |

## Local setup and reproduction

Use the existing Python environment, checkpoint, tokenizer and frontend dependencies. Ollama is already serving on this machine. On a machine where installation or model acquisition is required, run the following only after approval for those downloads. Start `ollama serve` only when an Ollama server is not already running. For an existing desktop instance, set the local-only option in the Ollama server settings and restart that instance. [Ollama local-only instructions](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)

```powershell
# Install only if Ollama is absent and software installation is authorized.
winget install --id Ollama.Ollama --exact
# In an Ollama server terminal if an instance is not already running.
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
# In another terminal. Pull only if the model is absent and downloads are authorized.
ollama list
ollama pull qwen2.5:3b
```

Start the backend from the repository root in its own PowerShell terminal. The startup script binds loopback, selects JSON storage, and sets the local authentication origin.

```powershell
$env:LLM_PROVIDER = 'ollama'
$env:LLM_MODEL = 'qwen2.5:3b'
$env:LLM_BASE_URL = 'http://127.0.0.1:11434'
.venv\Scripts\python.exe -m scripts.start_local_backend --port 8001 --frontend-port 5173
```

Start the frontend in a second terminal and open `http://localhost:5173`. Sign in, upload a document and choose **Réponse IA** in **Recherche**.

```powershell
Set-Location frontend
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Reproduce the tests and reports from the repository root. Report files use exclusive creation, so use a fresh path per run. A cold smoke observation requires that `ollama ps` shows the model is absent from memory before starting.

```powershell
$env:AGENT_BACKEND = 'local'
$env:PFA_PHASE1C_MONGO = '0'
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m scripts.evaluate_rag_phase3 --output reports/phase3/controlled-reproduction.json
.venv\Scripts\python.exe -m scripts.smoke_rag_phase3 --output reports/phase3/ollama-reproduction.json
Set-Location frontend
npm.cmd run test
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run build
```

## Remaining limits and recommended Phase 4

- Have the team review and adjudicate the draft questions against original pages, then collect a larger authorized French document-domain benchmark across PDFs, OCR scans, conflicts and unanswerable questions.
- Measure retrieval coverage, citation completeness, claim-level support, and false answers with human labels. Compare runtime options and cold/warm cost on the same queries before considering retrieval routing changes.
- Verify the six opt-in MongoDB integration cases on a disposable replica set. Treat Atlas verification as a separate authorized deployment gate.
- Implement authorized original-document retention and serving before PDF page navigation or source highlighting.

Phase 4 work was deferred.
