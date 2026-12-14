"""Claim structure and opt-in, local evidence consistency checks."""
import re
import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Reference = Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]?$")]


class ProposedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    text: str = Field(min_length=2, max_length=580)
    evidence_ids: list[Reference] = Field(min_length=1, max_length=10)


class ClaimOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    claims: list[ProposedClaim] = Field(max_length=6)
    partial: bool = False
    conflict: bool = False


class Claim(ProposedClaim):
    claim_id: str
    verification: Literal["source_validated", "support_estimated", "insufficient_support",
                          "verification_unavailable"] = "source_validated"
    findings: list[str] = Field(default_factory=list)


QUANTITY = re.compile(
    r"(?<!\w)(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[,.](\d+))?"
    r"\s*(%|€|euros?\b|dimensions?\b|exemples?\b|kg\b|millisecondes?\b|ms\b)",
    re.I,
)
QUOTATION = re.compile(r'«([^»]+)»|“([^”]+)”|"([^"]+)"')
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def quantities(text):
    pairs = {}
    for whole, decimal, unit in QUANTITY.findall(text):
        unit = unit.casefold().rstrip("s") if unit.casefold() != "ms" else "ms"
        unit = {"€": "euro", "milliseconde": "ms"}.get(unit, unit)
        value = int("".join(whole.split())), decimal.rstrip("0")
        pairs.setdefault(unit, set()).add(value)
    return pairs


def assess(claim, excerpts):
    """Conservative warnings for literal assertions. Lack of a warning is not entailment."""
    claim_text = normalized(claim.text)
    sources = [normalized(text) for text in excerpts]
    quotes = [next(value for value in match if value) for match in QUOTATION.findall(claim_text)]
    if any(not any(normalized(quote) in source for source in sources) for quote in quotes):
        return "insufficient_support", ["quotation_not_found"]
    dates = set(ISO_DATE.findall(claim_text))
    if dates and dates - set(ISO_DATE.findall(" ".join(sources))):
        return "verification_unavailable", ["literal_date_not_found"]
    for unit, values in quantities(claim_text).items():
        observed = set().union(*(quantities(source).get(unit, set()) for source in sources))
        # One directly stated value per side is eligible for a warning. Multiple values
        # may describe different entities or legitimate calculations.
        if len(values) == len(observed) == 1 and values != observed:
            return "verification_unavailable", ["quantity_mismatch_warning"]
    if any(claim_text.casefold().rstrip(".") in source.casefold() for source in sources):
        return "support_estimated", ["literal_text_match"]
    return "verification_unavailable", []


def validate_claims(output, evidence):
    for proposed in output.claims:
        if (re.search(r"[<>\[\]]", proposed.text)
                or any(ref not in evidence or not evidence[ref].text.strip() for ref in proposed.evidence_ids)):
            raise ValueError("Claim contains invalid evidence or markup")
    if output.conflict and len({ref for claim in output.claims for ref in claim.evidence_ids}) < 2:
        raise ValueError("A conflict needs at least two evidence references")
    return [Claim(claim_id=f"C{index}", text=claim.text, evidence_ids=list(dict.fromkeys(claim.evidence_ids)))
            for index, claim in enumerate(output.claims, 1)]
