"""Owner-scoped human review ledgers and immutable benchmark manifests."""
from hashlib import sha256
import json
from typing import Literal
import unicodedata
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .store import now
from .workspace_records import WorkspaceRecords

MAX_COLLECTIONS = 12
MAX_CASES = 24
MAX_EVENTS = 6
CATEGORY = Literal["exact", "definition", "paraphrase", "numeric", "table", "ocr", "columns",
                   "multi_passage", "multi_document", "followup", "unsupported"]


class Form(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CollectionCreate(Form):
    title: str = Field(min_length=2, max_length=100)
    split: Literal["development", "final"]
    supersedes: UUID | None = None


class EvidenceAnchor(Form):
    document_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    generation_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    chunk_id: str = Field(min_length=1, max_length=160)
    page: int = Field(ge=1, le=10000)
    group: str = Field(min_length=1, max_length=24, pattern=r"^[\w-]+$")
    excerpt: str = Field(min_length=3, max_length=700)


class DocumentScope(Form):
    document_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    generation_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class Draft(Form):
    question: str = Field(min_length=4, max_length=500)
    category: CATEGORY
    answerable: bool
    criteria: str = Field(min_length=3, max_length=700)
    evidence: list[EvidenceAnchor] = Field(default_factory=list, max_length=6)
    document_scope: list[DocumentScope] = Field(default_factory=list, max_length=6)


class Review(Form):
    decision: Literal["accept", "reject", "correct"]
    confidence: int = Field(ge=1, le=5)
    note: str = Field(min_length=3, max_length=500)
    adjudicated: bool
    correction: Draft | None = None


class Freeze(Form):
    protocol: str = Field(min_length=12, max_length=1500)


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                             allow_nan=False).encode("utf-8")).hexdigest()


def question_id(question):
    return digest(" ".join(unicodedata.normalize("NFC", question).casefold().split()))


def checked_draft(body, store):
    if body.answerable != bool(body.evidence):
        raise HTTPException(422, {"code": "answerability_and_evidence_mismatch"})
    evidence = []
    cache = {}
    scope = []
    keys = {(anchor.document_id, anchor.generation_id) for anchor in (*body.document_scope, *body.evidence)}
    if len(keys) > 6:
        raise HTTPException(422, {"code": "review_document_limit"})
    for document_id, generation_id in sorted(keys):
        if not store.reconcile_activation(document_id, generation_id):
            raise HTTPException(404, {"code": "source_unavailable"})
        generation = store._generation(generation_id)
        if generation.get("status") != "ready" or generation.get("document_id") != document_id:
            raise HTTPException(404, {"code": "source_unavailable"})
        cache[document_id, generation_id] = generation
        scope.append({"document_id": document_id, "generation_id": generation_id,
                      "document_fingerprint": generation["content_fingerprint"]})
    chunk_maps = {}
    for anchor in body.evidence:
        key = (anchor.document_id, anchor.generation_id)
        if key not in chunk_maps:
            chunk_maps[key] = {row["chunk_id"]: row for row in store._generation_rows(key[1])}
        generation, rows = cache[key], chunk_maps[key]
        row = rows.get(anchor.chunk_id)
        if (not row or row.get("page") != anchor.page or row.get("owner_id") != store.owner_id
                or row.get("document_id") != key[0] or row.get("generation_id") != key[1]):
            raise HTTPException(404, {"code": "evidence_unavailable"})
        offset = row["text"].find(anchor.excerpt)
        if offset == -1:
            raise HTTPException(422, {"code": "excerpt_not_in_published_chunk"})
        evidence.append(anchor.model_dump() | {"document_fingerprint": generation["content_fingerprint"],
                                               "chunk_character_offset": offset})
    return body.model_dump(exclude={"evidence", "document_scope"}) | {
        "question_fingerprint": question_id(body.question), "evidence": evidence, "document_scope": scope,
    }


def effective_case(case):
    for event in reversed(case["reviews"]):
        if event["correction"]:
            return event["correction"]
    return case["draft"]


def ensure_disjoint(collections, collection, draft):
    for other in collections.values():
        if other["split"] == collection["split"]:
            continue
        for case in other["cases"]:
            originals = [case["draft"], *(event["correction"] for event in case["reviews"] if event["correction"])]
            for previous in originals:
                fingerprints = {row["document_fingerprint"] for row in previous.get("document_scope", previous["evidence"])}
                if (previous["question_fingerprint"] == draft["question_fingerprint"]
                        or fingerprints & {row["document_fingerprint"] for row in draft.get("document_scope", draft["evidence"])}):
                    raise HTTPException(409, {"code": "development_final_overlap"})


class ReviewLedger:
    def __init__(self, store):
        self.store = store
        self.records = WorkspaceRecords(store, "research_reviews")

    def state(self):
        return self.records.get("collections")

    def list(self):
        return list((self.state() or {}).get("collections", {}).values())

    def mutate(self, change):
        state = self.state()
        collections = state["collections"] if state else {}
        result = change(collections)
        if not self.records.put("collections", {"collections": collections, "updated_at": now()},
                                state["revision"] if state else None):
            raise HTTPException(409, {"code": "review_revision_conflict"})
        return result

    def create(self, body):
        def operation(collections):
            if len(collections) >= MAX_COLLECTIONS:
                raise HTTPException(409, {"code": "review_collection_limit"})
            parent_id = body.supersedes.hex if body.supersedes else None
            parent = collections.get(parent_id) if parent_id else None
            if parent_id and (not parent or parent["status"] != "frozen" or parent["split"] != body.split):
                raise HTTPException(404, {"code": "frozen_parent_unavailable"})
            if parent_id and any(item.get("supersedes") == parent_id for item in collections.values()):
                raise HTTPException(409, {"code": "collection_successor_exists"})
            identifier = uuid4().hex
            collection = {"id": identifier, "title": body.title, "split": body.split,
                          "version": parent["version"] + 1 if parent else 1, "supersedes": parent_id,
                          "created_at": now(), "status": "draft", "cases": []}
            if parent:
                collection["cases"] = [{"id": uuid4().hex, "draft": effective_case(case),
                                        "reviews": [], "copied_from": case["id"]} for case in parent["cases"]]
            collections[identifier] = collection
            return collection

        return self.mutate(operation)

    def edit(self, identifier, change):
        def operation(collections):
            collection = collections.get(identifier)
            if not collection:
                raise HTTPException(404, {"code": "review_collection_unavailable"})
            if collection["status"] == "frozen":
                raise HTTPException(409, {"code": "evaluation_collection_frozen"})
            return change(collections, collection)

        return self.mutate(operation)

    def add(self, identifier, body):
        draft = checked_draft(body, self.store)

        def operation(collections, collection):
            if len(collection["cases"]) >= MAX_CASES:
                raise HTTPException(409, {"code": "review_case_limit"})
            ensure_disjoint(collections, collection, draft)
            if any(effective_case(case)["question_fingerprint"] == draft["question_fingerprint"]
                   for case in collection["cases"]):
                raise HTTPException(409, {"code": "duplicate_review_question"})
            case = {"id": uuid4().hex, "draft": draft, "reviews": [], "created_at": now()}
            collection["cases"].append(case)
            return case

        return self.edit(identifier, operation)

    def review(self, identifier, case_id, body):
        if (body.decision == "correct") != bool(body.correction) or body.decision == "reject" and body.adjudicated:
            raise HTTPException(422, {"code": "invalid_review_decision"})
        correction = checked_draft(body.correction, self.store) if body.correction else None

        def operation(collections, collection):
            case = next((row for row in collection["cases"] if row["id"] == case_id), None)
            if not case:
                raise HTTPException(404, {"code": "review_case_unavailable"})
            if len(case["reviews"]) >= MAX_EVENTS:
                raise HTTPException(409, {"code": "review_history_limit"})
            if correction:
                ensure_disjoint(collections, collection, correction)
                if any(row["id"] != case_id and effective_case(row)["question_fingerprint"] == correction["question_fingerprint"]
                       for row in collection["cases"]):
                    raise HTTPException(409, {"code": "duplicate_review_question"})
            event = body.model_dump(exclude={"correction"}) | {
                "correction": correction, "reviewer_id": self.store.owner_id, "reviewed_at": now(),
            }
            case["reviews"].append(event)
            return case

        return self.edit(identifier, operation)

    def freeze(self, identifier, body):
        def operation(collections, collection):
            if not collection["cases"] or any(
                not case["reviews"] or not case["reviews"][-1]["adjudicated"]
                or case["reviews"][-1]["decision"] == "reject" for case in collection["cases"]
            ):
                raise HTTPException(409, {"code": "adjudication_incomplete"})
            for case in collection["cases"]:
                effective = effective_case(case)
                if collection["split"] == "final" and not effective.get("document_scope"):
                    raise HTTPException(409, {"code": "final_document_scope_required"})
                ensure_disjoint(collections, collection, effective)
            collection.update(status="frozen", frozen_at=now(), protocol=body.protocol)
            collection["dataset_sha256"] = digest(collection)
            return collection

        return self.edit(identifier, operation)
