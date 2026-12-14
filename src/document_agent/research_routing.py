"""Deterministic signals for the experimental retrieval policy."""
import re

from .bm25 import tokenize

DEPTH = 20
LEXICAL_WEIGHT = .95


def needs_expansion(query, lexical):
    if re.search(r'\d|"|«|\b[A-Z]{2,}\b', query) and lexical:
        return False, "exact_term_signal"
    terms = {term for term in tokenize(query) if len(term) > 3}
    seen = {term for row, _ in lexical[:3] for term in tokenize(row["text"])}
    if not lexical or len(lexical) < 3:
        return True, "few_lexical_candidates"
    if terms and len(terms & seen) / len(terms) < .65:
        return True, "low_lexical_coverage"
    return False, "lexical_coverage"
