"""Small-corpus BM25; no external embedding service or model."""
from __future__ import annotations

import math
import re
from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256
from sys import getsizeof
from threading import Lock
from time import perf_counter
import unicodedata

from .provenance import canonical_json


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+(?:['’]\w+)*\b", text.casefold(), flags=re.UNICODE)


def rank_bm25(query: str, chunks: list[dict], top_k: int = 5) -> list[tuple[dict, float]]:
    if not chunks or not tokenize(query):
        return []
    docs = [Counter(tokenize(c["text"])) for c in chunks]
    avgdl = max(sum(sum(d.values()) for d in docs) / len(docs), 1e-9)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, freq in enumerate(docs):
        for term, count in freq.items():
            postings[term].append((i, count))
    scores = [0.0] * len(chunks)
    k1, b = 1.5, 0.75
    for term in set(tokenize(query)):
        matches = postings.get(term, ())
        idf = math.log1p((len(chunks) - len(matches) + 0.5) / (len(matches) + 0.5))
        for index, tf in matches:
            doclen = sum(docs[index].values())
            scores[index] += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doclen / avgdl))
    ranking = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i]["chunk_id"]))
    return [(chunks[i], scores[i]) for i in ranking[:top_k] if scores[i] > 0]


def rank_vectors(query_vector: list[float], chunks: list[dict], top_k: int = 5) -> list[tuple[dict, float]]:
    if not query_vector:
        return []
    results = []
    for c in chunks:
        v = c.get("embedding")
        if v is None or len(v) != len(query_vector):
            continue
        # Custom model emits L2 normalized vectors; dot product is cosine similarity.
        score = sum(float(x) * float(y) for x, y in zip(query_vector, v))
        results.append((c, score))
    return sorted(results, key=lambda row: (-row[1], row[0]["chunk_id"]))[:top_k]


LEXICAL_CONFIGS = ("L0", "L1", "L2", "L2-accent", "L4")
ELISIONS = frozenset(("c", "d", "j", "l", "m", "n", "qu", "s", "t", "jusqu", "lorsqu", "puisqu"))


def lexical_tokens(value: str, config: str) -> list[str]:
    if config not in LEXICAL_CONFIGS:
        raise ValueError("Unknown lexical configuration")
    if config in ("L2", "L2-accent", "L4"):
        value = unicodedata.normalize("NFC", value).translate(str.maketrans("’‘ʼ", "'''"))
    if config == "L2-accent":
        value = "".join(c for c in unicodedata.normalize("NFD", value)
                        if unicodedata.category(c) != "Mn")
    tokens = tokenize(value)
    if config in ("L1", "L4"):
        components = []
        for token in tokens:
            prefix, _, stem = token.replace("’", "'").partition("'")
            if prefix in ELISIONS and stem:
                components.append(stem)
        tokens.extend(components)
    return tokens


class BM25Index:
    """Precompute the original per-term contributions for an ordered snapshot."""

    def __init__(self, chunks, config="L0"):
        self.config = config
        start = perf_counter()
        tokens = [lexical_tokens(row["text"], config) for row in chunks]
        tokenized = perf_counter()
        counts = [Counter(terms) for terms in tokens]
        lengths = [len(terms) for terms in tokens]
        avgdl = max(sum(lengths) / max(len(chunks), 1), 1e-9)
        counted = perf_counter()
        postings = defaultdict(list)
        for i, freq in enumerate(counts):
            for term, tf in freq.items():
                postings[term].append((i, tf))
        posted = perf_counter()
        self.postings = {}
        for term, matches in postings.items():
            idf = math.log1p((len(chunks) - len(matches) + 0.5) / (len(matches) + 0.5))
            self.postings[term] = [
                (i, idf * (tf * 2.5) / (tf + 1.5 * (1 - 0.75 + 0.75 * lengths[i] / avgdl)))
                for i, tf in matches
            ]
        weighted = perf_counter()
        self.build_ms = {
            "tokenization": (tokenized - start) * 1000,
            "term_counts_and_avg_length": (counted - tokenized) * 1000,
            "postings": (posted - counted) * 1000,
            "document_frequency_and_weights": (weighted - posted) * 1000,
        }
        self.bytes = getsizeof(self.postings) + sum(
            getsizeof(term) + getsizeof(matches) + sum(
                getsizeof(pair) + getsizeof(pair[0]) + getsizeof(pair[1]) for pair in matches
            ) for term, matches in self.postings.items()
        )

    def search(self, query, chunks, top_k=5, *, timing=None):
        start = perf_counter()
        scores = defaultdict(float)
        for term in set(lexical_tokens(query, self.config)):
            for i, contribution in self.postings.get(term, ()):
                scores[i] += contribution
        scored = perf_counter()
        ranked = sorted(scores, key=lambda i: (-scores[i], chunks[i]["chunk_id"], i))
        results = [(chunks[i], scores[i]) for i in ranked[:top_k]]
        if timing is not None:
            timing.update(scoring_ms=(scored - start) * 1000, sorting_ms=(perf_counter() - scored) * 1000)
        return results


class LexicalCache:
    """Process-local bounded LRU. Search results always use the caller's rows."""

    def __init__(self, max_entries=8, max_bytes=32 * 1024 * 1024):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.bytes = 0
        self._entries = OrderedDict()
        self._lock = Lock()

    def index(self, chunks, scope=None, config="L0"):
        key = sha256(canonical_json((scope, config, 1.5, 0.75)).encode("utf-8"))
        for row in chunks:
            # Hash input in order because postings address ordinal positions.
            key.update(canonical_json((row.get("document_id"), row.get("generation_id"),
                                       row["chunk_id"], row["text"])).encode("utf-8"))
        fingerprint = key.digest()
        with self._lock:
            cached = self._entries.get(fingerprint)
            if cached is not None:
                self._entries.move_to_end(fingerprint)
                return cached
            index = BM25Index(chunks, config)
            if self.max_entries > 0 and index.bytes <= self.max_bytes:
                while self._entries and (len(self._entries) >= self.max_entries
                                         or self.bytes + index.bytes > self.max_bytes):
                    _, expired = self._entries.popitem(last=False)
                    self.bytes -= expired.bytes
                self._entries[fingerprint] = index
                self.bytes += index.bytes
            return index

    def search(self, query, chunks, top_k=5, scope=None):
        return self.index(chunks, scope).search(query, chunks, top_k)
