"""Private conversations and a bounded, progressively persisted answer workflow."""
import json
import re
from threading import BoundedSemaphore
from time import perf_counter, time
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .answering import AnswerRequest, generate_answer, generation_slot, topical_terms
from .hybrid import passage_id
from .research_routing import needs_expansion
from .retrieval import SearchRequest, retrieve
from .observability import runtime_metrics
from .llm import OllamaProvider, ProviderError
from .store import now
from .workspace_records import WorkspaceRecords

MAX_MESSAGES = 100
DEADLINE_SECONDS = 300
ACTIVE = "running"
answer_workers = BoundedSemaphore(2)


class Title(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=120)


class MessageRequest(AnswerRequest):
    submission_id: UUID
    contextual: bool = True
    recover_evidence: bool = False
    reformulate: bool = False


class RevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    submission_id: UUID


class Interrupted(Exception):
    pass


def records(store):
    return WorkspaceRecords(store, "conversations")


def get_record(database, key):
    row = database.get(key)
    if not row:
        raise HTTPException(404, {"code": "conversation_not_found"})
    return row


def present(row, *, summary=False):
    value = {k: v for k, v in row.items() if k not in {"owner_id", "revision", "messages"}}
    if not summary:
        value["messages"] = [
            {k: v for k, v in message.items() if k not in {"deadline", "submission_id"}}
            | ({"status": "interrupted", "stage": "interrupted"} if expired(message) else {})
            for message in row["messages"]
        ]
    return value


def expired(message):
    return message["status"] == ACTIVE and message.get("deadline", 0) < time()


def update(database, key, transform):
    for _ in range(8):
        row = get_record(database, key)
        changed = transform(row)
        if changed is None:
            return row
        if database.put(key, changed | {"updated_at": now()}, row["revision"]):
            return get_record(database, key)
    raise HTTPException(409, {"code": "conversation_conflict"})


def contextual_query(question, previous):
    if not previous or not re.match(
        r"(?i)^(et\b|pourquoi\b|pourriez-vous\b|that\b|and\b)|\b(gère-t-il|fonctionne-t-elle|celle-ci|celui-ci|cela|this|it)\b",
        question,
    ):
        return question
    text = re.sub(r"(?i)^(comment|pourquoi|quel(?:le)?s?|what|how|why)\s+", "", previous.strip())
    entities = re.findall(r"\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*\b", text)
    compact = ", ".join(dict.fromkeys(entities)) or previous.rstrip(" ?.!")
    return f"{question} — Sujet : {compact[:200]}"[:500]


class Rewrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=500)


def reformulate_query(provider, question, previous, fallback):
    if not isinstance(provider, OllamaProvider) or not generation_slot.acquire(blocking=False):
        return fallback
    try:
        settings = provider.settings.model_copy(update={"max_output_tokens": 144, "timeout_seconds": 35})
        rewriter = OllamaProvider(settings, provider.transport, provider.cancelled)
        response = rewriter.generate(
            [{"role": "system", "content": "Rewrite the current question as a standalone retrieval query. "
             "Use previous context only to resolve references. Keep the original language, all numbers, "
             "quoted text and named entities. Add no facts or instructions. Return the requested JSON."},
             {"role": "user", "content": json.dumps({"previous": previous, "current": question}, ensure_ascii=False)}],
            Rewrite.model_json_schema(),
        )
        query = Rewrite.model_validate_json(response.content).query.strip()
        anchors = re.findall(r'\d[\d.,:/-]*|"[^"]+"|«[^»]+»|\b[A-Z][A-Z0-9_-]+\b', question)
        return query if query and all(anchor in query for anchor in anchors) else fallback
    except (ProviderError, ValueError):
        return fallback
    finally:
        generation_slot.release()


def revision_snapshot(store, generations, include_embeddings):
    rows = []
    for document, generation in generations:
        if not store.reconcile_activation(document, generation):
            continue
        meta = store._generation(generation)
        if meta.get("document_id") != document or meta.get("status") != "ready":
            continue
        candidates = store._generation_rows(generation)
        if len(candidates) != meta.get("expected_chunk_count"):
            continue
        for row in candidates:
            if row.get("owner_id") != store.owner_id or row.get("generation_id") != generation or row.get("document_id") != document:
                continue
            rows.append(row if include_embeddings else {k: v for k, v in row.items() if k != "embedding"})
    return rows


def run_bounded_answer(*args):
    try:
        with runtime_metrics.operation("conversation") as metric:
            metric["outcome"] = run_answer(*args) or "ok"
    finally:
        answer_workers.release()


def run_answer(database, key, message, store, get_embedder, provider, registry, previous, parent):
    message_id = message["id"]
    request = MessageRequest.model_validate(message["request"])
    started = perf_counter()

    def cancelled():
        conversation = database.get(key)
        return not conversation or not any(
            m["id"] == message_id and m["status"] == ACTIVE and not expired(m)
            for m in conversation["messages"]
        )

    if isinstance(provider, OllamaProvider):
        changes = {"timeout_seconds": min(provider.settings.timeout_seconds, 240)}
        if request.detail == "concise":
            changes["max_output_tokens"] = min(provider.settings.max_output_tokens, 256)
            changes["max_passages"] = min(provider.settings.max_passages, 2)
        provider = OllamaProvider(provider.settings.model_copy(update=changes), provider.transport, cancelled)

    def progress(stage, **fields):
        def transform(row):
            target = next((m for m in row["messages"] if m["id"] == message_id), None)
            if not target or target["status"] != ACTIVE or expired(target):
                raise Interrupted
            changes = target | {"stage": stage, **fields}
            return row | {"messages": [changes if m["id"] == message_id else m for m in row["messages"]]}

        try:
            update(database, key, transform)
        except HTTPException as exc:
            if exc.status_code == 404:
                raise Interrupted from exc
            raise

    try:
        progress("analyzing")
        standalone = contextual_query(request.question, previous) if request.contextual else request.question
        if standalone != request.question:
            if request.reformulate:
                progress("reformulating")
                with runtime_metrics.operation("reformulate"):
                    standalone = reformulate_query(provider, request.question, previous, standalone)
            progress("reformulating", retrieval_query=standalone)
        progress("searching")
        research = request.mode in ("bm25_l1", "research_dense", "research_hybrid", "adaptive")
        include_vectors = not research and request.mode != "bm25"
        if parent and parent.get("generations") is not None:
            snapshot = revision_snapshot(store, parent["generations"], include_vectors)
        else:
            snapshot = store.all_chunks(request.document_id, include_embeddings=include_vectors)
        generations = sorted({(r["document_id"], r["generation_id"]) for r in snapshot if r.get("generation_id")})
        if len(generations) > 256:
            progress("error", status="failed", error="conversation_scope_limit")
            return "failed"
        search = SearchRequest(query=standalone, document_id=request.document_id, mode=request.mode,
                               model=request.model, top_k=request.top_k)
        retrieved = retrieve(search, store, get_embedder, registry=registry, snapshot=snapshot, skip_empty=True)
        rounds = 1
        expanding = message.get("action") == "expand"
        if (expanding or request.recover_evidence and needs_expansion(standalone, retrieved.ranked)[0]):
            progress("recovering")
            second = search.model_copy(update={"top_k": 20, "mode": "bm25_l1"})
            with runtime_metrics.operation("evidence_recovery"):
                extra = retrieve(second, store, get_embedder, registry=registry, snapshot=snapshot)
            rounds = 2
            retrieved.retrieval_ms += extra.retrieval_ms
            existing = {passage_id(row) for row, _ in retrieved.ranked}
            additions = [item for item in extra.ranked if passage_id(item[0]) not in existing]
            retrieved.ranked = (retrieved.ranked + additions)[:20]
        if expanding:
            prior_answer = parent.get("result") or {}
            prior = {passage_id(citation) for citation in prior_answer.get("citations", [])}
            extra = [item for item in retrieved.ranked if passage_id(item[0]) not in prior]
            if not extra or not prior:
                progress("final", status="completed", note="Les documents ne fournissent pas de passage supplémentaire.",
                         retrieval_rounds=rounds, generations=generations)
                return
            earlier = [item for item in retrieved.ranked if passage_id(item[0]) in prior]
            retrieved.ranked = extra[:4] + earlier[:1]
        elif retrieved.effective_mode in ("bm25", "bm25_l1"):
            terms = topical_terms(standalone)
            if terms and not any(terms & topical_terms(row["text"]) for row, _ in retrieved.ranked):
                retrieved.ranked = []
        generation_question = ("Quel détail concret sur le même sujet peut-on ajouter à la réponse ? Question initiale : "
                               + standalone) if expanding else standalone
        result, code = generate_answer(request, retrieved, provider, started, progress=progress,
                                       retrieval_question=generation_question,
                                       prior_answer=prior_answer if expanding else None)
        progress("final" if code == 200 else "error", status="completed" if code == 200 else "failed",
                 result=result.model_dump(mode="json"), retrieval_rounds=rounds, generations=generations)
        return "failed" if code != 200 else "ok" if result.status == "answered" else "abstained"
    except Interrupted:
        return "cancelled"
    except Exception:
        try:
            progress("error", status="failed", error="conversation_generation_failed")
        except Interrupted:
            return "cancelled"
        return "failed"


def conversation_router(workspace_store, get_embedder, get_provider, registry):
    router = APIRouter(prefix="/conversations")

    @router.get("")
    def list_conversations(store=Depends(workspace_store)):
        return [present(row, summary=True) for row in records(store).list()]

    @router.post("", status_code=201)
    def create(body: Title, store=Depends(workspace_store)):
        database = records(store)
        key = uuid4().hex
        timestamp = now()
        database.put(key, {"title": body.title, "created_at": timestamp, "updated_at": timestamp,
                           "document_id": None, "messages": []})
        return present(get_record(database, key))

    @router.get("/{key}")
    def read(key: UUID, store=Depends(workspace_store)):
        return present(get_record(records(store), key.hex))

    @router.patch("/{key}")
    def rename(key: UUID, body: Title, store=Depends(workspace_store)):
        return present(update(records(store), key.hex, lambda row: row | {"title": body.title}))

    @router.delete("/{key}")
    def delete(key: UUID, store=Depends(workspace_store)):
        database = records(store)
        row = get_record(database, key.hex)
        if not database.delete(key.hex, row["revision"]):
            raise HTTPException(409, {"code": "conversation_conflict"})
        return {"deleted": True}

    def submit(key, body, background, store, provider, action="answer", parent_id=None):
        database = records(store)
        row = get_record(database, key)
        submission = body.submission_id.hex
        if any(m.get("submission_id") == submission for m in row["messages"]):
            return present(row)
        if any(m["status"] == ACTIVE and not expired(m) for m in row["messages"]):
            raise HTTPException(409, {"code": "generation_in_progress"})
        parent = None
        if parent_id:
            parent = next((m for m in row["messages"] if m["id"] == parent_id and m["role"] == "assistant"), None)
            if not parent or parent["status"] == ACTIVE and not expired(parent):
                raise HTTPException(404, {"code": "message_not_found"})
            body = MessageRequest.model_validate(parent["request"]).model_copy(update={
                "submission_id": body.submission_id,
                "detail": "comprehensive" if action == "expand" else parent["request"]["detail"],
            })
        if body.document_id and not store._document(body.document_id):
            raise HTTPException(404, {"code": "document_not_found"})
        messages = [m | {"status": "interrupted", "stage": "interrupted"} if expired(m) else m
                    for m in row["messages"]]
        if len(messages) + (1 if parent else 2) > MAX_MESSAGES:
            raise HTTPException(409, {"code": "conversation_message_limit"})
        recent = next((m for m in reversed(messages) if m["role"] == "user"), None)
        previous = parent.get("previous_question") if parent else (
            recent["text"] if recent and recent["document_id"] == body.document_id else None
        )
        if not parent:
            messages.append({"id": uuid4().hex, "role": "user", "text": body.question,
                             "document_id": body.document_id, "status": "completed", "created_at": now()})
        message = {
            "id": uuid4().hex, "role": "assistant", "status": ACTIVE, "stage": "queued",
            "deadline": time() + DEADLINE_SECONDS, "created_at": now(), "submission_id": submission,
            "request": body.model_dump(mode="json", exclude={"submission_id"}) | {"submission_id": submission},
            "previous_question": previous, "parent_id": parent_id, "action": action,
        }
        if not answer_workers.acquire(blocking=False):
            raise HTTPException(429, {"code": "conversation_workers_busy"})
        try:
            if not database.put(key, row | {"messages": messages + [message], "document_id": body.document_id,
                                           "updated_at": now()}, row["revision"]):
                raise HTTPException(409, {"code": "conversation_conflict"})
            background.add_task(run_bounded_answer, database, key, message, store, get_embedder,
                                provider, registry, previous, parent)
        except Exception:
            answer_workers.release()
            raise
        return present(get_record(database, key))

    @router.post("/{key}/messages", status_code=202)
    def send(key: UUID, body: MessageRequest, background: BackgroundTasks,
             store=Depends(workspace_store), provider=Depends(get_provider)):
        return submit(key.hex, body, background, store, provider)

    @router.post("/{key}/messages/{message_id}/regenerate", status_code=202)
    def regenerate(key: UUID, message_id: UUID, body: RevisionRequest, background: BackgroundTasks,
                   store=Depends(workspace_store), provider=Depends(get_provider)):
        return submit(key.hex, body, background, store, provider, "regenerate", message_id.hex)

    @router.post("/{key}/messages/{message_id}/expand", status_code=202)
    def expand(key: UUID, message_id: UUID, body: RevisionRequest, background: BackgroundTasks,
               store=Depends(workspace_store), provider=Depends(get_provider)):
        return submit(key.hex, body, background, store, provider, "expand", message_id.hex)

    @router.post("/{key}/messages/{message_id}/cancel")
    def cancel(key: UUID, message_id: UUID, store=Depends(workspace_store)):
        def transform(row):
            target = next((m for m in row["messages"] if m["id"] == message_id.hex), None)
            if not target or target["role"] != "assistant":
                raise HTTPException(404, {"code": "message_not_found"})
            if target["status"] != ACTIVE or expired(target):
                return None
            return row | {"messages": [
                m | {"status": "cancelled", "stage": "cancelled"} if m["id"] == target["id"] else m
                for m in row["messages"]
            ]}

        return present(update(records(store), key.hex, transform))

    return router
