# Phase 1C — Database integration and reliability validation

## Executive summary

Phase 1C is partially complete. The isolated replica-set configuration, six opt-in integration tests, consistency review and Atlas verification procedure are ready. The real MongoDB run is pending because neither local Docker engine endpoint was available and no native server was found. The existing suites passed. Production storage, retrieval, checkpoint and BM25 defaults were left unchanged. No Atlas connection, dataset access, software installation or image pull occurred.

## Environment availability

| Check | Result |
|---|---|
| Docker and Compose | Docker CLI 29.6.1 and Compose v5.2.0 installed. Compose configuration parsed successfully. |
| Docker daemon | Docker Desktop service stopped and no Desktop backend process observed. The Linux engine pipe and default Windows engine pipe were missing, including on an escalated read-only retry. |
| Cached MongoDB image | Inventory unavailable without the daemon. Image presence is unknown. |
| Native MongoDB | No `mongod` or `mongosh` on PATH, native MongoDB service/process or standard MongoDB program directory found. No TCP listener on 27017 or 27183 was observed. |
| Repository infrastructure | No existing Docker Compose or real MongoDB test suite found before this phase. PyMongo is 4.20.0. Git remains on unborn `master` with an empty tracked baseline. |

## Isolated architecture and reproduction

[compose.phase1c.yml](compose.phase1c.yml) defines one Linux MongoDB container in a dedicated Compose project. It binds host port 27183 to IPv4 loopback and uses private container networking. Ephemeral mounts hold the server data and config. The health check initializes the single-member replica set and waits for a writable primary. The integration suite uses its fixed local endpoint, validates the replica-set and member identity before writes, and allocates a fresh `pfa_phase1c_<uuid>` database for each test. The suite ignores production configuration and credentials. It drops only its own random test database during teardown. A one-member replica set exercises replica-set commands, primary reads and majority acknowledgements. Multi-member failover and multi-node durability remain outside its coverage. The host client uses direct connection because the advertised member address is internal to Compose. [MongoDB replica-set setup](https://www.mongodb.com/docs/manual/tutorial/deploy-replica-set/) · [PyMongo connection targets](https://www.mongodb.com/docs/languages/python/pymongo-driver/current/connect/connection-targets/)

After manually starting the local Linux Docker engine, confirm port 27183 is free and confirm the image exists. Use a cached compatible image through `PFA_PHASE1C_MONGO_IMAGE` if its tag differs. Record the image ID or digest with the eventual test results. If the image is missing, a separately authorized download would be `docker --host $engine pull mongo:8.0`. Compose is configured to use the cache only.

```powershell
$engine = 'npipe:////./pipe/dockerDesktopLinuxEngine'
docker --host $engine image inspect mongo:8.0 --format '{{.Id}} {{json .RepoDigests}}'
docker --host $engine compose -f compose.phase1c.yml up -d --wait --wait-timeout 120 --pull never
docker --host $engine compose -f compose.phase1c.yml ps
$env:PFA_PHASE1C_MONGO = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -m pytest -q -rs -p no:cacheprovider tests/integration/test_mongo_storage.py
```

After test execution, run the teardown scoped to the dedicated project. This discards the synthetic replica set and its ephemeral data.

```powershell
Remove-Item Env:PFA_PHASE1C_MONGO -ErrorAction SilentlyContinue
docker --host $engine compose -f compose.phase1c.yml down
```

When explicitly enabled, failure to reach the intended primary is a fixture setup error. Default collection skips the six cases without opening a connection. Bootstrapping and the health check were validated syntactically. Container execution remains unverified.

## Integration methodology and results

**Real MongoDB run:** zero passed, zero failed, six skipped in the default test run. The scenarios below are implemented in [test_mongo_storage.py](tests/integration/test_mongo_storage.py). The existing local and collection-double tests executed successfully.

| Scenario | Real-server procedure and assertions | Evidence available now |
|---|---|---|
| Publication and retrieval visibility | Publish and replace through the store. Inspect persisted revision, pointer, chunk metadata and registry from a second client. Compare lexical and dense visibility and exercise a captured old snapshot. | Pending real server. Test doubles and local-store regressions passed. |
| Concurrent publication | Start two independent clients from revision 1, release them together, expect one winner and a single revision increment. Assert the loser has no receipt and its rows remain invisible. Run a second race using distinct documents. | Pending real server. Existing double and local CAS tests passed. |
| Partial write and retry | Preseed the second physical chunk ID to provoke a MongoDB ordered bulk duplicate-key error after one insert. Check generation status and visibility before and after a fresh retry. Include a reserved-then-abandoned generation and a sealed unpublished one. | Pending actual server bulk-write behavior. Existing doubles verified interrupted staging and retry paths. |
| Acknowledgement and recovery | Inject a Python timeout after an acknowledged CAS or before sending it. Observe stored receipts through a second client and verify that a subsequent publication preserves prior receipts. | Injection procedure pending real storage. Existing application-level fault injection passed. These cases do not simulate a real packet failure or election. |
| Rollback | Reject absent and foreign generations. Restore a previously published version and race a subsequent rollback against replacement at the same CAS barrier. Verify the winner and retained history. | Pending real server. Existing rollback, revision and retention tests passed using local storage and doubles. |
| Legacy and migration | Seed unversioned text with a NaN vector, publish compatible and incompatible records, compare lexical visibility and dense eligibility, fail an invalid replacement, re-embed synthetic text using the local serving model and confirm original legacy data remains. Check repeated deliberate publication advances the revision and exposes one active generation. | Pending real server. Existing local/double inventory and local read-only CLI tests passed. |

The existing inventory CLI accepts local JSON and has no apply mode. The new suite uses the shared inventory method directly on MongoDB and uses the regular publication path for synthetic re-embedding. The compatibility inventory classifies embedding space and registry identity. Individual malformed vectors can still be caught at dense retrieval even when their document's declared space matches. A fresh deliberate re-embedding is a new generation, so a migration operator should skip compatible active documents on resume. Unknown legacy provenance is preserved.

## Database consistency review and defects

- MongoDB's unique `_id` fields identify catalog documents, reserved generations, manifests and physical chunks. Physical chunk IDs include the generation ID so retained generations can reuse a logical chunk ID. The application validates the chunk IDs and source locations before sealing. An ordinary `generation_id` index is a future provisioning decision. Runtime initialization performs no index writes.
- First publication inserts a catalog record. Replacement and rollback match the logical ID and observed revision. The same single-document update changes the active pointer, advances the revision and appends the operation receipt. This removes the application-level gap between committing the pointer and recording the receipt. Acknowledgement loss can still leave the client's outcome uncertain. Receipt lookup on the primary with majority read concern resolves confirmed publication, and ambiguous absence retains the ready generation.
- Failed-stage handling only changes records with staging status. A successfully published generation is already sealed. An interrupted or conflicting ready generation may have no receipt, so its status is insufficient evidence for cleanup. MongoDB reads materialize one pointer per document and check expected active chunk counts. This is a per-document visibility contract. It does not establish a cluster-wide snapshot, failover timing or causal behavior across shards.
- Driver retries and receipt reconciliation do not make full uploads idempotent. Each deliberate retry reserves a new generation and uses a fresh revision. Registry upserts are keyed by manifest identity. Staging is owned by one attempt, and an interrupted attempt should be inspected using its operation ID before retry or retirement.
- No confirmed production correctness defect warranted a code change during this phase. Server-side claims above describe the implementation and remain subject to the live isolated run.

## Conservative retention policy

The current runtime keeps every generation and receipt. No destructive cleanup utility exists or runs here. For a future manual pilot, always retain the active generation, at least the two most recent previously published generations per document, and every published generation retired within 30 days. These are candidate minimums, with longer retention if rollback or incident review requires it. Keep failed staging records for at least seven days for diagnosis. An unresolved acknowledgement, a ready unpublished generation or a potentially interrupted writer remains protected until positively reconciled.

Before any manual cleanup, take a backup, drain and establish quiescence for all writers and readers, verify current pointers and receipts again, exclude rollback targets, and review exact candidate IDs. In-flight searches can rely on older captured pointers. Age alone cannot establish reader safety. Keep receipts or a durable recovery record for unresolved operations, and monitor catalog document size and per-collection disk growth. The read-only retention classifier helps with inventory and is insufficient as authorization to delete.

## Disposable Atlas verification procedure

Atlas-specific behavior is **unverified against Atlas**. After separate authorization, use a disposable deployment and a unique database with synthetic chunks. Provision the legacy collection and its `__versioned`, `__documents`, `__generations` and `__manifests` siblings. Print the planned definition without connecting:

```powershell
.\.venv\Scripts\python.exe scripts/create_atlas_vector_index.py --database pfa_phase1c_atlas_disposable --legacy-collection chunks
```

1. In the disposable deployment, create the planned vector index on `chunks__versioned` with 128 dimensions, cosine similarity and filter fields for `generation_id` and `embedding_space_id`. Check the resulting definition, status and queryability. Publish valid vectors with the registered serving manifest. Add incompatible and legacy fixtures and verify their absence from dense results. [MongoDB search index status](https://www.mongodb.com/docs/manual/reference/operator/aggregation/listSearchIndexes/)
2. Use a stable small fixture and a fixed query with known nearest neighbors. Capture eligible physical IDs from the primary and compare to the exact Atlas coverage set. Verify that accepted Atlas requests return `mode=vector_atlas`. Include a staging generation deliberately closer to the query than every active row, then confirm staging does not affect accepted coverage or top-k. Check retired and incompatible generations in the same way. [MongoDB Atlas vector search filters](https://www.mongodb.com/docs/vector-search/query/aggregation-stages/vector-search-stage/?deployment-type=atlas&embedding=byo&interface=driver&language=python)
3. Change the configured index name to an absent test index and verify the effective mode is `vector_local` with `requested_mode=vector_atlas` and a fallback reason. Verify returned IDs against exhaustive local search. Restore the intended index. Repeat on immediately published replacements by timing from the acknowledged CAS to the first accepted request for the new generation. Poll at a fixed interval such as 250 ms, record all modes and query times, and report interval resolution and runs where no fallback window was observable. Include repeated updates and one rollback.
4. Measure total latency and separately time the document snapshot read, vector validation, index listing, exact coverage query and local scoring. Use warm and cold requests and report p50 and p95 across multiple fixture sizes approaching the current 1,000-row cap. Verify the explicit fallback at 1,001 eligible rows. Full coverage requires materializing and validating compatible vectors, an index check, and retrieval of every eligible ID for comparison. Network, CPU and BSON filter costs grow with active chunks and generation count. Treat this implementation as a small-corpus correctness check.

## Regression results and readiness

| Check | Phase 1B | Phase 1C |
|---|---:|---:|
| Backend existing tests | 62 passed | 62 passed |
| MongoDB integration scenarios | — | 0 passed, 0 failed, 6 skipped |
| Frontend Vitest | 4 passed | 4 passed |
| Frontend type checking and lint | Passed | Passed |
| Compose config | — | Parsed successfully |

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:PFA_PHASE1C_MONGO -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest -q -rs -p no:cacheprovider
Push-Location frontend
npm.cmd run test
npm.cmd run typecheck
npm.cmd run lint
Pop-Location
```

The active-only Phase 1A benchmark was not rerun because Phase 1C made no production storage or retrieval changes. The held-out split remained untouched. The existing local baseline supports offline Phase 2 development once authorized. Real MongoDB acceptance and disposable Atlas verification remain gates for database-dependent deployment or migration.

## Files created

- `compose.phase1c.yml`
- `tests/integration/test_mongo_storage.py`
- `PHASE_1C_DATABASE_INTEGRATION.md`
