"""Pack a ranked snapshot into bounded, attributable evidence."""
from dataclasses import dataclass, field
import unicodedata

from .grounding import INSTRUCTIONS, estimate_tokens, messages
from .llm import Message, Settings


@dataclass(frozen=True)
class Evidence:
    citation_id: str
    document_id: str
    generation_id: str | None
    chunk_id: str
    filename: str
    page: int
    extraction_method: str | None
    text: str
    truncated: bool

    def prompt_entry(self):
        return {"id": self.citation_id, "text": self.text, "truncated": self.truncated}


@dataclass
class Context:
    evidence: dict[str, Evidence] = field(default_factory=dict)
    omitted: dict[int, str] = field(default_factory=dict)
    truncated_ranks: list[int] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    estimated_input_tokens: int = 0


def build_context(question: str, ranked: list[tuple[dict, float]], settings: Settings,
                  instructions=INSTRUCTIONS) -> Context:
    context = Context()
    entries = []
    def prompt(entries):
        return messages(question, entries, instructions)

    base = estimate_tokens(prompt(entries))
    limit = min(settings.context_window - settings.max_output_tokens, base + settings.evidence_budget)
    seen = set()
    generations = {}
    for rank, (row, _) in enumerate(ranked, 1):
        document_id, generation_id = row["document_id"], row.get("generation_id")
        previous = generations.setdefault(document_id, generation_id)
        if previous != generation_id:
            raise ValueError("Mixed document generations in retrieval snapshot")
        text = row["text"].strip()
        normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
        if not normalized or normalized in seen:
            context.omitted[rank] = "empty" if not normalized else "duplicate"
            continue
        if len(entries) >= settings.max_passages:
            context.omitted[rank] = "passage_limit"
            continue
        citation_id = f"S{len(entries) + 1}"
        entry = {"id": citation_id, "text": text, "truncated": False}
        if estimate_tokens(prompt([*entries, entry])) > limit:
            entry["truncated"] = True
            low, high = 0, len(text)
            while low < high:
                middle = (low + high + 1) // 2
                entry["text"] = text[:middle]
                if estimate_tokens(prompt([*entries, entry])) <= limit:
                    low = middle
                else:
                    high = middle - 1
            prefix = text[:low].rstrip()
            if low < len(text) and not text[low].isspace():
                prefix = prefix.rsplit(maxsplit=1)[0] if len(prefix.split()) > 1 else ""
            if len(prefix) < 32:
                context.omitted[rank] = "context_budget"
                continue
            entry["text"] = prefix
            context.truncated_ranks.append(rank)
        seen.add(normalized)
        entries.append(entry)
        context.evidence[citation_id] = Evidence(
            citation_id, document_id, generation_id, row["chunk_id"], row["filename"], row["page"],
            row.get("extraction_method", "pdf_text") if generation_id else row.get("extraction_method"),
            entry["text"], entry["truncated"],
        )
    context.messages = prompt(entries)
    context.estimated_input_tokens = estimate_tokens(context.messages)
    return context
