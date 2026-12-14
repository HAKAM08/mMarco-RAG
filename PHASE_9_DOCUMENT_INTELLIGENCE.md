# Phase 9 · Document intelligence and application validation

## 1. Executive summary

DocuMind has an opt-in PDF ingestion path that selects native extraction or OCR by page, records quality warnings and builds chunks capped at 192 tokens with the existing tokenizer. BM25 L0, V3 serving embeddings and local Qwen2.5 3B remain the defaults. Original bytes, immutable generations and historical citations retain their existing contracts.

## 2. Baseline audit

The legacy native route used PyMuPDF text sorted by position and 200-word chunks with 40-word overlap. It flattened whitespace, could interleave columns and skipped scans without a native text layer. The existing Indra route handled images and scanned PDFs but flattened text and delegated the entire file to the converter.

The seven-page synthetic French fixture contains two columns, a ruled table, a long technical paragraph, an image-only scan, a mixed page, rotated native text and a blank page. Native baseline indexed pages 1, 2, 3, 5 and 6. It omitted the scan-only page and the scanned portion of page 5. The longest chunk reached 414 BPE tokens. Password and corrupt input were tested independently.

## 3. Page classification

Native letter counts, damaged characters and embedded image coverage identify reliable native, image-only, mixed, insufficient, suspicious, empty and failed pages. Reliable native pages skip OCR. Mixed pages retain the native extraction and OCR contribution, with verbatim repeated native text removed from the OCR contribution. Page summaries record methods and warnings. Classification is heuristic.

## 4. OCR preprocessing

The page raster is derived without changing the source. The default preserves color. An optional grayscale autocontrast preset is available. Indra supplies its existing orientation handling. The advanced route limits the derived raster to approximately six megapixels and a 4,000-pixel edge. It permits at most 24 OCR attempts, bounds embedded image pixels and shares a per-process OCR request slot. No new OCR model was downloaded.

## 5. OCR measurements

Cached Indra achieved 0% normalized CER and WER on two synthetic pages with both raster presets. Numerical token recall and accented-character recall were 100% in each condition. This sample showed no recognition gain from contrast. The report JSON records both transcriptions and single-run latency per page and preset. [Synthetic results](reports/phase9/synthetic.json)

## 6. Document structure

The native extractor keeps blocks, physical pages and approximate block coordinates. It detects a clearly separated two-column layout, limits heading and list heuristics to observable formatting, and marks repeated edge text without deleting it. Indra line geometry is retained in its rotated raster coordinate system. It is not used as a native PDF highlight.

## 7. Tables and technical content

Ruled native tables with complete distinct headers can produce labeled rows such as `Moteur: Boréal | Puissance (kW): 24 | Régime (tr/min): 900`. Native blocks remain searchable. The viewer opens the actual page even when generated row text cannot be matched as a contiguous source highlight. Scanned tables retain source images and OCR text. Formula recognition and reliable scanned cell reconstruction remain unsupported.

## 8. Chunking

The advanced path uses native blocks and recognized rows as passage boundaries and splits oversized blocks using actual tokenizer offsets and a checked 192-token limit. The combined policy creates more chunks than the baseline. It retains physical page and extraction provenance. The chunk-only variant removes truncation without recovering missing scan evidence.

## 9. Generation management

`POST /documents/upload-intelligent?preset=none` uses authenticated multipart ingestion. Uploading the same owned bytes with another extraction policy creates a new generation. Policy versions and page reports persist with publication. A test verified original bytes and historical page access across replacement and rejected a second user's access. There is no automatic migration.

## 10. Retrieval comparison

The nine synthetic questions use authored page-and-span requirements. Fixed hybrid uses L1 with lexical weight .85 and V7 compact. Adaptive compact retains the existing policy.

| Design | Chunks | Over token cap | Span retention | L0 evidence R@5 / R@10 | Compact R@5 / R@10 | Fixed hybrid R@5 / R@10 |
|---|---:|---:|---:|---:|---:|---:|
| Legacy native and windows | 6 | 1 | 66.7% | 66.7% / 66.7% | 66.7% / 66.7% | 66.7% / 66.7% |
| Improved extraction and word windows | 7 | 1 | 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Baseline native with token cap | 8 | 0 | 66.7% | 66.7% / 66.7% | 66.7% / 66.7% | 66.7% / 66.7% |
| Improved extraction and chunking | 24 | 0 | 100% | 100% / 100% | 88.9% / 100% | 100% / 100% |

On the combined design BiGRU achieved 88.9% and 94.4% at ranks 5 and 10. L1 and adaptive compact achieved 100% at both. These results are fixture-specific and do not establish real-document retrieval quality. [Per-query measures and rankings](reports/phase9/synthetic.json)

## 11. Conversational UI

The React renderer supports headings, paragraphs, lists, emphasis, tables, inline code and fenced code. It treats HTML and link targets as text. Source buttons use the validated citation records. The library exposes opt-in analysis, an optional contrast control, upload activity and persisted page quality summaries. It does not show per-page live progress. Real concise, detailed and comprehensive answer runs passed on the synthetic PDF. The initial comprehensive run abstained, and the subsequent prompt version asks for the supported direct fact before requesting additional detail.

## 12. Browser verification

Browser automation exposed no supported surface before or after the restart. The manual procedure below uses a disposable workspace. Component tests and HTTP validation are distinct from real browser verification.

## 13. Screenshots

No browser screenshots are available. The synthetic PDF was rendered for fixture layout inspection.

## 14. MongoDB verification

After virtualization was enabled, Docker Desktop started the MongoDB 8.0.40 replica set on loopback port 27183 with temporary storage. All eight integration cases passed. The suite covers concurrent revision updates, duplicate record creation, owner isolation, cancelled and published embedding sidecar visibility, advanced PDF generation replacement, exact original access across replacement, and rollback. A BSON measurement at the 2,000-vector capacity with 160-character keys was about 3.44 MB before the manifest. No live Atlas connection was used.

## 15. Security verification

The new route uses the existing session, CSRF middleware, owner scope and 12 MiB and 150-page limits. The HTTP run verified cross-account denials for originals, quality metadata and conversations. Regression tests cover historical citations after replacement, malformed documents, unsafe markup and existing conversation isolation. OCR concurrency is bounded per process.

## 16. CPU and memory

One seven-page run measured 54.6 ms for baseline extraction and 642.5 ms for advanced extraction, including OCR. Benchmark peak working set was 694 MB including loaded models and OCR. An observed Ollama runner peak was 2.27 GB. These measurements describe a single workstation and small fixture. [Timing artifact](reports/phase9/synthetic.json)

## 17. Human annotation

The review packet defines document and generation fingerprints, exact evidence spans, physical pages, reviewer confidence, transcription and adjudication. Authorized development materials and human reviewers are pending. The final collection remains unfrozen and unscored. [Review packet](reports/phase9/human-review.json)

## 18. Evaluation readiness

The Phase 8 promotion gates remain intact. Require at least +1 percentage point evidence Recall@5 over L0 within 2× its warm p95, or at most .5 points of loss to the selected fixed hybrid with at least 25% lower warm p95. Use paired intervals and require no observed isolation or citation-provenance regression. D100 exclusion remains unverified. The original independent mMARCO held-out file was not accessed in Phase 9.

## 19. Regression and real HTTP runs

The final backend suite passed **185 tests**, including all eight tests against the disposable MongoDB replica set. [JUnit results](reports/phase9/backend-junit.xml)

The final document HTTP run passed 16 checks covering OCR and native extraction, source access, three detail levels and citation provenance. End-to-end answer times including polling were 12.1 s concise, 14.0 s detailed and 14.8 s comprehensive. The separate conversation HTTP run passed all 26 checks for follow-ups, expansion, cancellation, abstention and cross-account isolation. The frontend suite passed 21 tests, TypeScript, ESLint and the production build. Vite reported a 513.44 kB JavaScript chunk. [Document HTTP](reports/phase9/ollama-http-final.json) · [Conversation HTTP](reports/phase9/conversation-final.json)

## 20. Reproduction

Run the application from separate terminals with the existing Indra cache and local Qwen model.

```powershell
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:LLM_PROVIDER = 'ollama'
$env:LLM_MODEL = 'qwen2.5:3b'
.venv\Scripts\python.exe -m scripts.start_local_backend --port 8001 --frontend-port 5173 --data-directory data/app/phase9-browser
```

```powershell
Set-Location frontend
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.venv\Scripts\python.exe -m scripts.evaluate_phase9 --output reports/phase9/synthetic-reproduction.json
$env:AGENT_BACKEND = 'local'
.venv\Scripts\python.exe -m pytest -q
```

To reproduce HTTP verification, start a second backend with `--port 18019 --frontend-port 15179 --data-directory data/app/phase9-http-reproduction` using the same environment.

```powershell
.venv\Scripts\python.exe -m scripts.smoke_phase9 --output reports/phase9/http-reproduction.json
.venv\Scripts\python.exe -m scripts.smoke_phase8 --url http://127.0.0.1:18019 --origin http://localhost:15179 --output reports/phase9/conversation-reproduction.json
```

Generate the browser fixture in the disposable directory.

```powershell
.venv\Scripts\python.exe -c "from pathlib import Path; from scripts.evaluate_phase9 import fixture; Path('data/app/phase9-audit.pdf').write_bytes(fixture())"
```

1. Visit `http://localhost:5173` and register a disposable account.
2. Upload the fixture as **PDF texte**, then upload the same bytes as **Analyse par page · Texte et OCR**. Check pages 4, 5 and 7 in the extraction summary.
3. Open the conversational assistant. Ask about A17 pressure and the Boréal motor table. Open citations and verify physical pages 4 and 2.
4. Test a follow-up and expansion, select a V7 model, reindex the test document, and ask another question about it.
5. Reload to verify history. Cancel a generation, switch to a second disposable account, and verify isolation. Inspect desktop and mobile widths and capture screenshots.

```powershell
docker --host npipe:////./pipe/dockerDesktopLinuxEngine compose -f compose.phase1c.yml up -d --wait
$env:PFA_PHASE1C_MONGO = '1'
.venv\Scripts\python.exe -m pytest -q tests/integration/test_mongo_storage.py
```

```powershell
Set-Location frontend
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
```

## 21. Changed files

- Backend in `src/document_agent/document_intelligence.py`, `ocr_ingest.py`, `api_indra.py`, `api.py`, `indexing.py`, `store.py` and `answering.py`.
- Frontend in `frontend/src/components/answer-markdown.tsx`, `pages/research.tsx`, `pages/library.tsx`, `api.ts`, `styles.css` and `answer-markdown.test.tsx`.
- Evaluation and tests in `scripts/evaluate_phase9.py`, `scripts/smoke_phase9.py`, `tests/test_phase9.py` and `tests/integration/test_mongo_storage.py`.
- Report and structured results in `reports/phase9/`.

## 22. Remaining limitations

Human-adjudicated real-document quality, a frozen final test, browser verification, hard scanned table cases, per-page progress events and workload-scale measurements remain open.

## 23. Recommended Phase 10

Collect authorized course and technical PDFs with independent transcriptions, adjudicate their evidence and freeze the final protocol before evaluating promotion. Verify the manual browser flow on desktop and mobile and measure OCR resource usage on representative batches.
