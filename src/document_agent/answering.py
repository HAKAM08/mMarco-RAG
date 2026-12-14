"""Structured answer orchestration and deterministic citation resolution."""
import logging
import re
from threading import BoundedSemaphore
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .evidence import Context, build_context
from .bm25 import lexical_tokens
from .grounding import CLAIM_INSTRUCTIONS, CLAIM_PROMPT_VERSION, INSTRUCTIONS, PROMPT_VERSION
from .hybrid import passage_id
from .llm import Provider, ProviderError
from .retrieval import Mode, ResearchModel, RetrievalResult, RoutingMetadata, elapsed_ms
from .verification import Claim, ClaimOutput, assess, validate_claims
from .observability import runtime_metrics

logger = logging.getLogger(__name__)
generation_slot = BoundedSemaphore(1)
ABSTENTION = "Les passages consultés ne suffisent pas pour répondre de manière fiable à cette question."
Reference = Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]?$")]
Status = Literal["answered", "insufficient_evidence", "no_eligible_documents",
                 "generation_unavailable", "generation_failed", "invalid_generated_response"]

COMMON_TERMS = frozenset(
    "avec dans quel quels quelle quelles pour comment pourquoi sans dont sont entre après apres".split()
)


def topical_terms(text):
    return {word for word in lexical_tokens(text, "L1") if len(word) > 3 and word not in COMMON_TERMS}


def literal_addendum(question, context, previous_sources, prior_answer):
    """Return a new source sentence when it shares specific terms with the original evidence."""
    earlier = [cite["supporting_excerpt"] for cite in prior_answer["citations"]]
    covered = topical_terms(" ".join(earlier + [item["text"] for item in prior_answer["claims"]]))
    topic = topical_terms(question) & covered
    if len(topic) < 2:
        return []
    for ref, evidence in context.evidence.items():
        key = (evidence.document_id or "", evidence.generation_id or "", evidence.chunk_id)
        if key in previous_sources:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", evidence.text):
            sentence = sentence.strip()
            terms = topical_terms(sentence)
            if (not 32 <= len(sentence) <= 260 or sentence[-1] not in ".!?"
                    or re.search(r"[<>\[\]«»]", sentence)
                    or len(topic & terms) < 2 or not terms - covered
                    or any(sentence.casefold() in excerpt.casefold() for excerpt in earlier)):
                continue
            claims = validate_claims(ClaimOutput.model_validate({
                "claims": [{"text": f"« {sentence} »", "evidence_ids": [ref]}],
            }), context.evidence)
            claims[0].verification = "support_estimated"
            claims[0].findings = ["literal_text_match"]
            return claims
    return []


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=2, max_length=500)
    document_id: str | None = Field(default=None, min_length=1, max_length=128)
    mode: Mode = "bm25"
    top_k: int = Field(default=10, ge=1, le=20, strict=True)
    verify_support: bool = Field(default=False, strict=True)
    model: ResearchModel = "v7-bigru"
    detail: Literal["concise", "detailed", "comprehensive"] | None = None


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str = Field(max_length=4000)


class Citation(BaseModel):
    citation_id: Reference
    document_id: str
    generation_id: str | None
    chunk_id: str
    filename: str
    page: int
    extraction_method: str | None
    supporting_excerpt: str
    truncated: bool


class AnswerRetrieval(BaseModel):
    requested_mode: Mode
    effective_mode: Mode
    top_k: int
    candidate_count: int
    context_passage_count: int = 0
    fallback_reason: str | None = None
    omitted_ranks: dict[int, str] = Field(default_factory=dict)
    truncated_ranks: list[int] = Field(default_factory=list)
    estimated_input_tokens: int | None = None
    routing: RoutingMetadata | None = None


class GenerationMetadata(BaseModel):
    provider: str
    model: str
    prompt_version: str = PROMPT_VERSION
    duration_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_load_ms: float | None = None
    tokens_per_second: float | None = None


class Timings(BaseModel):
    snapshot_ms: float
    retrieval_ms: float
    context_ms: float | None = None
    parsing_ms: float | None = None
    citation_validation_ms: float | None = None
    semantic_verification_ms: float | None = None
    total_ms: float = 0


class AnswerResponse(BaseModel):
    answer_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    status: Status = "insufficient_evidence"
    answer: str | None = None
    reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    partial: bool = False
    conflict: bool = False
    retrieval: AnswerRetrieval
    generation: GenerationMetadata
    timings: Timings


def resolve_citations(generated: GeneratedAnswer, context: Context) -> list[Citation]:
    answer = generated.answer.strip()
    if not answer:
        return []
    inline = re.findall(r"\[(S[1-9][0-9]?)\]", answer)
    # Require canonical individual markers and plain text. The browser also escapes all text.
    if (not inline
            or re.search(r"[<>\[\]]", re.sub(r"\[(S[1-9][0-9]?)\]", "", answer))
            or not re.sub(r"\[(S[1-9][0-9]?)\]", "", answer).strip()
            or any(ref not in context.evidence for ref in inline)):
        raise ValueError("Invalid inline citation or answer")
    citations = []
    for ref in dict.fromkeys(inline):
        source = context.evidence[ref]
        citations.append(Citation(
            citation_id=ref, document_id=source.document_id, generation_id=source.generation_id,
            chunk_id=source.chunk_id, filename=source.filename, page=source.page,
            extraction_method=source.extraction_method, supporting_excerpt=source.text,
            truncated=source.truncated,
        ))
    return citations


def generate_answer(body: AnswerRequest, retrieval: RetrievalResult, provider: Provider,
                    started: float, *, progress=lambda _: None, retrieval_question=None,
                    prior_answer=None) -> tuple[AnswerResponse, int]:
    claim_protocol = getattr(provider, "claim_output", False)
    schema = ClaimOutput if claim_protocol else GeneratedAnswer
    result = AnswerResponse(
        question=body.question,
        retrieval=AnswerRetrieval(requested_mode=retrieval.requested_mode,
                                  effective_mode=retrieval.effective_mode, top_k=body.top_k,
                                  candidate_count=len(retrieval.ranked), fallback_reason=retrieval.fallback_reason,
                                  routing=retrieval.routing),
        generation=GenerationMetadata(provider=provider.name, model=provider.model,
                                      prompt_version=CLAIM_PROMPT_VERSION if claim_protocol else PROMPT_VERSION),
        timings=Timings(snapshot_ms=retrieval.snapshot_ms, retrieval_ms=retrieval.retrieval_ms),
    )

    def finish(code: int):
        result.timings.total_ms = elapsed_ms(started)
        runtime_metrics.record("retrieval", result.timings.retrieval_ms)
        if result.timings.citation_validation_ms is not None:
            runtime_metrics.record("citation_validation", result.timings.citation_validation_ms,
                                   "ok" if code == 200 else "failed")
        logger.info("rag_answer id=%s status=%s reason=%s mode=%s candidates=%d passages=%d "
                    "timings=%s generation_ms=%s input_tokens=%s output_tokens=%s",
                    result.answer_id, result.status, result.reason, retrieval.effective_mode,
                    result.retrieval.candidate_count, result.retrieval.context_passage_count,
                    result.timings.model_dump(), result.generation.duration_ms,
                    result.generation.input_tokens, result.generation.output_tokens)
        return result, code

    if not retrieval.ranked:
        if not retrieval.searchable_chunks:
            result.status = "no_eligible_documents"
            result.reason = "no_searchable_content"
        else:
            result.reason = "empty_retrieval"
        result.answer = ABSTENTION
        return finish(200)

    progress("preparing_context")
    stage = perf_counter()
    instructions = CLAIM_INSTRUCTIONS if claim_protocol else INSTRUCTIONS
    detail_instruction = {
        "concise": "Réponds directement à la question en une ou deux affirmations brèves. Écarte les détails connexes.",
        "detailed": "Donne les détails utiles dans des affirmations distinctes, en restant centré sur la question.",
        "comprehensive": ("Commence par le fait demandé, même si un seul passage suffit. Ajoute seulement les "
                          "précisions et les divergences que les sources établissent et qui répondent à la question."),
    }
    if body.detail:
        instructions += "\n" + detail_instruction[body.detail]
        result.generation.prompt_version += "-" + body.detail + "-v2"
    if prior_answer:
        instructions += ("\nRédige un complément à la réponse déjà donnée. La question initiale indique le sujet. "
                         "Indique un détail concret d'un passage qui complète ce sujet, par exemple une donnée "
                         "conservée, une condition ou une étape. N'explique pas de nouveau le mécanisme principal. "
                         "Si aucun passage ne contient un détail pertinent, retourne une liste vide.")
        result.generation.prompt_version += "-expansion-v2"
    context = build_context(retrieval_question or body.question, retrieval.ranked, provider.settings, instructions)
    result.timings.context_ms = elapsed_ms(stage)
    result.retrieval.context_passage_count = len(context.evidence)
    result.retrieval.omitted_ranks = context.omitted
    result.retrieval.truncated_ranks = context.truncated_ranks
    result.retrieval.estimated_input_tokens = context.estimated_input_tokens
    if not context.evidence:
        result.reason = "no_context_evidence"
        result.answer = ABSTENTION
        return finish(200)

    progress("generating")
    if not generation_slot.acquire(blocking=False):
        result.status, result.reason = "generation_unavailable", "provider_busy"
        return finish(503)
    error_code = None
    stage = perf_counter()
    try:
        with runtime_metrics.operation("llm_generation"):
            output = provider.generate(context.messages, schema.model_json_schema())
    except ProviderError as exc:
        error_code = exc.code
    finally:
        result.generation.duration_ms = elapsed_ms(stage)
        generation_slot.release()
    if error_code:
        result.reason = error_code
        if error_code in {"provider_disabled", "provider_configuration_invalid",
                          "runtime_unavailable", "model_unavailable"}:
            result.status = "generation_unavailable"
            return finish(503)
        if error_code == "provider_invalid_response":
            result.status = "invalid_generated_response"
            return finish(502)
        result.status = "generation_failed"
        return finish(504 if error_code == "provider_timeout" else 502)

    progress("validating")
    result.generation.input_tokens = output.input_tokens
    result.generation.output_tokens = output.output_tokens
    result.generation.model_load_ms = output.load_ms
    result.generation.tokens_per_second = output.tokens_per_second
    stage = perf_counter()
    try:
        if len(output.content) > 16000:
            raise ValueError("Generated output exceeds limit")
        generated = schema.model_validate_json(output.content)
    except (ValidationError, ValueError):
        result.timings.parsing_ms = elapsed_ms(stage)
        result.status, result.reason = "invalid_generated_response", "invalid_output_schema"
        return finish(502)
    result.timings.parsing_ms = elapsed_ms(stage)

    stage = perf_counter()
    try:
        if isinstance(generated, ClaimOutput):
            result.claims = validate_claims(generated, context.evidence)
            result.partial, result.conflict = generated.partial, generated.conflict
            if prior_answer:
                previous_sources = {passage_id(row) for row in prior_answer["citations"]}
                previous_claims = {c["text"].casefold().rstrip(". ") for c in prior_answer["claims"]}
                retained = [
                    claim for claim in result.claims
                    if claim.text.casefold().rstrip(". ") not in previous_claims and any(
                        (context.evidence[ref].document_id or "", context.evidence[ref].generation_id or "",
                         context.evidence[ref].chunk_id) not in previous_sources
                        for ref in claim.evidence_ids
                    )
                ]
                if len(retained) < len(result.claims):
                    result.partial, result.conflict = bool(retained), False
                result.claims = retained
                if not result.claims:
                    result.claims = literal_addendum(body.question, context, previous_sources, prior_answer)
                    if result.claims:
                        result.reason = "extractive_addendum"
                        result.partial = True
            answer_text = format_claims(result.claims)
        else:
            answer_text = generated.answer.strip()
        result.citations = resolve_citations(GeneratedAnswer(answer=answer_text), context)
    except ValueError:
        result.timings.citation_validation_ms = elapsed_ms(stage)
        result.status, result.reason = "invalid_generated_response", "invalid_citations_or_content"
        return finish(502)
    result.timings.citation_validation_ms = elapsed_ms(stage)
    if isinstance(generated, ClaimOutput) and body.verify_support and result.claims:
        stage = perf_counter()
        for claim in result.claims:
            claim.verification, claim.findings = assess(
                claim, [context.evidence[ref].text for ref in claim.evidence_ids])
        retained = [claim for claim in result.claims if claim.verification != "insufficient_support"]
        if len(retained) < len(result.claims):
            result.partial = bool(retained)
            result.reason = "claims_removed"
            result.conflict = False
            result.claims = retained
            answer_text = format_claims(retained)
            result.citations = resolve_citations(GeneratedAnswer(answer=answer_text), context)
        result.timings.semantic_verification_ms = elapsed_ms(stage)
    if result.citations:
        result.status = "answered"
        result.answer = answer_text
    else:
        result.answer, result.reason = ABSTENTION, result.reason or "model_abstained"
    return finish(200)


def format_claims(claims):
    return "\n".join(f"{claim.text} " + " ".join(f"[{ref}]" for ref in claim.evidence_ids)
                     for claim in claims)
