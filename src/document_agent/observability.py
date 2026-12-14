"""Bounded, process-local counters with no request payloads or identifiers."""
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from math import ceil, isfinite
from threading import Lock
from time import perf_counter

STAGES = frozenset({
    "document_extract", "document_embed", "document_publish", "ocr", "chunking",
    "search", "answer", "upload", "comparison", "reindex", "conversation", "reformulate",
    "retrieval", "llm_generation", "citation_validation", "evidence_recovery", "ocr_evaluation",
})
OUTCOMES = frozenset({"ok", "failed", "cancelled", "abstained", "busy"})


class RuntimeMetrics:
    def __init__(self):
        self.lock = Lock()
        self.samples = defaultdict(lambda: deque(maxlen=256))
        self.counts = defaultdict(Counter)
        self.active = Counter()

    def record(self, stage, milliseconds, outcome="ok"):
        if stage not in STAGES or outcome not in OUTCOMES or not isfinite(milliseconds) or milliseconds < 0:
            return
        with self.lock:
            self.samples[stage].append(milliseconds)
            self.counts[stage][outcome] += 1

    @contextmanager
    def operation(self, stage):
        if stage not in STAGES:
            yield
            return
        start = perf_counter()
        result = {"outcome": "ok"}
        with self.lock:
            self.active[stage] += 1
        try:
            yield result
        except BaseException:
            result["outcome"] = "failed"
            raise
        finally:
            self.record(stage, (perf_counter() - start) * 1000, result["outcome"])
            with self.lock:
                self.active[stage] -= 1

    def snapshot(self):
        with self.lock:
            return {stage: self.summary(stage) for stage in sorted(set(self.samples) | set(self.active))}

    def summary(self, stage):
        ordered = sorted(self.samples[stage])

        def percentile(fraction):
            return round(ordered[ceil(len(ordered) * fraction) - 1], 3) if ordered else None

        return {"active": self.active[stage], "samples": len(ordered), "outcomes": dict(self.counts[stage]),
                "p50_ms": percentile(.5), "p95_ms": percentile(.95)}


runtime_metrics = RuntimeMetrics()
