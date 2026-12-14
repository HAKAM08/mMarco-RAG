# Phase 2.5 — Authentication and private document workspaces

## Executive summary

DocuMind AI now supports registration, login, session restoration and logout through its existing React/Vite interface and FastAPI backend. Every private request is authenticated before route execution. New PDF and OCR documents belong to the authenticated workspace. BM25, exhaustive vector, experimental hybrid, and Atlas selection use that owner's eligible snapshot. Legacy records remain in their original storage and are inaccessible from ordinary workspaces.

The repository has no Git commit. Inspection found no Phase 3 report, answer implementation, conversation persistence, document download or public rollback endpoint. Both FastAPI entry points share the fail-closed authorization middleware. The exception list covers the authentication endpoints and minimal public health. Interactive API docs and OpenAPI require a session. System metadata is now on authenticated GET /system/status, which the frontend uses.

## Authentication flow

```mermaid
sequenceDiagram
    participant B as Browser
    participant P as Same-origin Vite or HTTPS proxy
    participant A as FastAPI
    participant S as Accounts and sessions
    B->>P: GET auth/csrf
    P->>A: Forward request
    A-->>B: HttpOnly CSRF cookie and token response
    B->>A: POST register or login with Origin and CSRF header, via proxy
    A->>S: Create account or verify Argon2id
    A->>S: Store hash of new random session token
    A-->>B: Public user and HttpOnly session cookie
    B->>A: GET auth/me after refresh
    A->>S: Validate and refresh idle deadline
    A-->>B: Public user and private workspace access
    B->>A: POST logout with CSRF
    A->>S: Revoke session
    A-->>B: 204 and expired cookies
```

### Accounts

The typed account record stores an immutable random UUID, display name, email, normalized email, password hash, active flag and UTC Unix creation/update times. Registration rejects extra fields. New accounts have ordinary workspace permissions. Names are 2–100 printable characters after whitespace normalization. Email policy trims whitespace, accepts an ASCII local part and dotted DNS-style domain, and lowercases the whole address for uniqueness. It performs neither provider-specific dot/plus normalization nor email verification. MongoDB uses normalized email as the collection's unique primary key. JSON registration compares and inserts while holding the existing cross-process file lock and publishes by atomic file replacement.

Argon2id uses 19 MiB, two iterations and parallelism one. Five synthetic hash/verify operations measured local medians of 43.2/44.0 ms. There are at most four password-hashing jobs per process. Workers use the threadpool for blocking auth work, and successful checks can upgrade outdated parameters with a conditional hash update. Unknown accounts use a dummy Argon2id check and the same 401 payload as an incorrect or disabled account. Passwords accept 15–256 Unicode code points at registration with no composition rules or truncation. Registration returns 409 for an already registered normalized email, which trades signup clarity for possible account enumeration. Authentication JSON requests are streamed with a 16 KiB bound. Login allows eight attempts and registration five per client IP per process per minute. A bounded limiter rejects excess attempts with 429. [OWASP Argon2 guidance](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html) · [NIST password guidance](https://pages.nist.gov/800-63-4/sp800-63b.html)

### Session and request security

The server generates 32 random bytes per session and stores only the SHA-256 token digest, owner, email reference and expiry metadata. The defaults are 30 minutes idle and 12 hours absolute. An active session refresh observes both deadlines. Explicit logout deletes the session record and clears both cookies. Successful login or registration issues a new cookie and revokes the session previously presented by that browser. A failed session write after registration can leave a valid account that can log in.

Production uses host-only Secure HttpOnly SameSite=Strict cookies with the __Host- prefix and Path=/, without Domain. The backend requires an HTTPS request scheme and an explicit HTTPS browser origin. The localhost exception requires AGENT_AUTH_LOCAL_HTTP=1 and an exact http://localhost origin with its port. Ports do not isolate cookies on localhost. Avoid running unrelated applications on the same hostname when using development credentials. Serve the browser and API from one origin. No credentialed cross-origin CORS is configured.

The CSRF bootstrap gives same-origin JavaScript a random token and sets the same value in an HttpOnly host-only cookie. Unsafe requests, including login, registration, logout, OCR and search, must present that token in X-CSRF-Token and send the exact configured Origin. Fetch Metadata rejects non-same-origin browser submissions when present. Token comparisons are constant time and cookies are not written to browser storage. API responses carry Cache-Control: no-store and X-Content-Type-Options: nosniff. The API maps expected failures to stable codes without raw DB errors or credential logging.

### Endpoints

| Endpoint | Behavior |
|---|---|
| GET /health | Minimal public liveness |
| GET /auth/csrf | Bootstrap CSRF cookie and header value |
| POST /auth/register | Create account, establish session, return public user with 201 |
| POST /auth/login | Verify credentials, rotate session, return public user |
| GET /auth/me | Restore session, return public user, or 401 |
| POST /auth/logout | Revoke presented session, expire cookies, return 204 |
| GET /system/status and GET /documents | Authenticated status and owner-only inventory |
| POST /documents/upload, /documents/upload-ocr and /ocr/preview | Authenticated and CSRF-protected ingestion or preview |
| POST /search | Authenticated and CSRF-protected owner-scoped retrieval, 404 for an absent or foreign explicit document scope |

## Private document storage and retrieval

```mermaid
flowchart LR
  S["Server session"] --> O["Trusted owner UUID"]
  O --> W["Owner-scoped store and active generation queries"]
  W --> A["Eligible owner snapshot"]
  A --> B["Owner-keyed BM25 cache"]
  A --> D["Registered and numerically valid dense vectors"]
  D --> V["Exhaustive vector scoring"]
  D --> T["Atlas owner, generation and space filters"]
  T -->|Coverage unavailable| V
  B --> H["Optional hybrid fusion"]
  V --> H
```

The logical ID for a new upload is SHA-256 over a fixed domain label, owner UUID and source-byte SHA-256. The source hash is also retained separately. Chunk IDs include the owned document ID and page/chunk indices. Catalog entries, generations, chunks and activation receipts carry the owner. The generation CAS, rollback and completeness checks remain in place. Original PDF and image files are not persisted by the existing ingestion pipeline. OCR temporary processing follows the authenticated route.

Local JSON uses data/app/accounts.json and one workspace subdirectory per validated owner UUID. Filenames do not determine paths. The normal API never opens the old shared document store as a workspace. MongoDB uses shared versioned collections with owner predicates in catalog, generation, chunk and publication queries. Collection names remain configured as before. Accounts and sessions use documind_users and documind_sessions. The API binds the authenticated workspace before listing or scoring. For future provisioning consider ordinary indexes on documents (owner_id, _id), generations (owner_id, document_id), chunks (owner_id, generation_id), and sessions (expires_at). MongoDB expiry is enforced by query predicates. A future expired-session maintenance policy can periodically remove only expired records. The runtime performs no index DDL.

BM25 computes posting lists, frequencies and corpus statistics after owner scope is applied. Cache identity explicitly includes owner and optional document scope. Exhaustive retrieval validates compatible vectors in that snapshot. Hybrid shares one owner snapshot across branches and retains explicit fallback reporting. Atlas additionally requires an owner_id vector filter alongside generation_id and embedding_space_id. An index lacking that filter triggers a scoped exhaustive fallback. Atlas hits also have to match the complete authorized snapshot of physical IDs; foreign or stale IDs are rejected. Use the existing offline index planner to print the proposed new definition. Future live index provisioning must be explicit and authorized.

## Legacy recovery

Unowned rows and prior unowned generations are preserved and excluded from private search and listing. No account gets them by default. The planner is offline and read-only. It inventories a local legacy JSON or compatible offline export, verifies the selected active user, requires explicit document IDs, reports page and space metadata, and flags destination collisions. Example from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/plan_legacy_workspace.py --dry-run --legacy-json .\data\app\chunks.json --accounts-json .\data\app\accounts.json --target-user YOUR_USER_UUID --document LEGACY_SOURCE_SHA256
```

For future recovery, back up the source data and manifests, confirm authorization for each selected source, and reconcile the dry-run against the intended destination. Publish a new destination generation with remapped IDs and preserved source/page/chunk metadata. Retain vectors only when their existing provenance and registry can be verified and the vectors pass validation. Re-embed legacy text when the vector space is unknown or incompatible. Refuse an existing destination unless an operator explicitly resolves the conflict. Keep the source untouched, verify owned lexical and dense behavior, and stage any rollback plan before execution. The utility has no apply mode. For MongoDB use authorized offline exports for planning. No migration ran in this phase.

## Frontend and future RAG

The French login and registration cards use the existing design tokens and branding. They include labeled inputs, visibility control, confirmation, accessible errors and pending states. Startup checks the session before mounting the private routes. The account menu displays identity and logout; empty workspaces prompt the user to import a document. Dashboard counts are derived solely from the authenticated document list.

Workspace state is keyed to the user and kept in memory. The previous shared sessionStorage history is removed. Request epochs discard responses across logout and account changes, and a browser-supplied workspace expectation header can reject a stale tab without conveying authorization. Browser tab notifications carry no identity or private data and trigger a fresh server session check. Focus rechecks a mounted session. In-flight work authorized before logout may complete against the original owner's workspace; its response is discarded after session change.

Future answer, citation, history, download and mutation endpoints must take trusted user context, use the same scoped store, and verify generation ownership at every read and citation resolution. Server conversation and answer stores must bind owner on creation and query. Streaming and delayed writes need explicit session-change handling, without falling back to global retrieval.

## Install, run and verify

Argon2-cffi 25.1.0 was already installed in the current virtual environment. To reproduce dependency setup from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements_document_agent.txt -r requirements_indra_ocr.txt
```

The backend reads environment variables or the existing .env without overriding process settings. See [.env.example](.env.example). For a local run, explicitly override the backend to avoid inheriting a MongoDB target. Use a separate empty data directory for disposable testing. Start the backend in one terminal:

```powershell
$env:AGENT_BACKEND = 'local'
$env:AGENT_AUTH_LOCAL_HTTP = '1'
$env:AGENT_PUBLIC_ORIGIN = 'http://localhost:5173'
.\.venv\Scripts\python.exe -m uvicorn src.document_agent.api_indra:app --host 127.0.0.1 --port 8001
```

Start the existing frontend in another terminal:

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Open http://localhost:5173. Register a disposable account, refresh, upload a synthetic PDF and preview an image. In a separate browser profile register a second account, verify an empty library, upload its own document, and run each local retrieval mode from both accounts. Check logout and reload. Use the exact host and origin in the command. If port 8001 is already in use, choose a free backend port and set DOCUMIND_PROXY_TARGET to its loopback URL before starting Vite.

HTTPS deployment must use a same-origin proxy with the exact AGENT_PUBLIC_ORIGIN and local HTTP mode disabled. Trust forwarded HTTPS and client-IP headers only from the reverse proxy via explicit Uvicorn proxy trust configuration. Set proxy body size and upstream time limits. The process-local auth rate limit is a development-scale control and requires shared edge limits for a multi-worker or public deployment. Use backups, restricted filesystem/database permissions and a bounded session retention policy. Email verification, password reset, MFA/OAuth, administrative account management, quotas and production security review remain future work.

## Verification and changed files

| Check | Phase 2 | Phase 2.5 |
|---|---:|---:|
| Python pytest | 69 passed, 6 skipped | 85 passed, 6 skipped |
| React Vitest | 5 passed | 9 passed |
| TypeScript and ESLint | Passed | Passed |

Python dependency verification reported no broken requirements.

Actual local HTTP verification ran through Uvicorn and the Vite proxy on disposable ports 18001 and 15173 because the usual backend port was already in use. The smoke test used temporary data, two synthetic accounts, the real V3 encoder and cached offline Indra. It verified registration, login, refresh-equivalent cookie reuse through /auth/me, empty second workspace, separate PDFs, OCR preview, identical-upload isolation, cross-document 404s, scoped BM25/vector/hybrid results and logout invalidation. Both temporary servers were stopped. Frontend forms, restoration, logout, unauthorized responses and late search results were tested with Vitest browser utilities. A full interactive browser and live MongoDB/Atlas were not exercised.

- Backend implementation in `src/document_agent/auth.py`, `api.py`, `api_indra.py`, `store.py` and `indexing.py`.
- React changes in `frontend/src/api.ts`, `app.tsx`, `pages/authentication.tsx`, `pages/research.tsx`, `styles.css` and `frontend/vite.config.ts`.
- Regression fixtures and tests in `tests/conftest.py`, `tests/test_authentication.py`, `tests/test_document_agent_phase1.py`, `tests/test_indra_integration.py`, `tests/test_advanced_retrieval.py`, `tests/test_storage_reliability.py` and `frontend/src/workspace.test.tsx`. The existing HTTP tests now obtain real disposable test sessions. Browser result history remains available across routes within the same authenticated workspace, and the former persisted-history assertion now verifies that private excerpts are absent from browser storage.
- Offline planner `scripts/plan_legacy_workspace.py`, installation and environment files `requirements_document_agent.txt`, `.env.example`, `.gitignore`, the frontend and OCR READMEs and this report.

Live MongoDB account/session integration and Atlas owner-prefilter verification remain deployment gates. The real-server Phase 1C suite stayed opt-in. No live database, held-out dataset, existing private document, model weights or historical benchmark artifact was accessed or modified for this phase.
