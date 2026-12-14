"""Freeze disjoint development and nested pools from a pinned quarantine."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import blake2b
import json
import math
import random
import time

from scripts.acquire_mmarco_v5c import SOURCE_PLAN, publish_json, research_file, sha, workdir
from scripts.prepare_mmarco_v2 import FIELDS, build_groups, sig
from scripts.v5_common import TRAIN, VALIDATION, read_split

THRESHOLD = .82


def hashes(value, field):
    text = sig(value)
    parts = list(text) if field == "query" else text.split()
    width = 4 if field == "query" else 3
    size = min(width, len(parts))
    return {int.from_bytes(blake2b("\x01".join(parts[i:i+size]).encode(), digest_size=8).digest(), "big")
            for i in range(len(parts) - size + 1)} if size else set()


class NearIndex:
    """Prefix join with deterministic shingle ordering and exact Jaccard verification."""
    def __init__(self, rows):
        self.entries = {"query": [], "passage": []}
        self.postings = {"query": defaultdict(list), "passage": defaultdict(list)}
        seen = {"query": set(), "passage": set()}
        for row in rows:
            for field in FIELDS:
                kind = "query" if field == "query" else "passage"
                text = sig(row[field])
                if text in seen[kind]:
                    continue
                seen[kind].add(text)
                shingles = hashes(text, field)
                self.entries[kind].append(shingles)
        self.frequency = {kind: Counter(token for shingles in entries for token in shingles)
                          for kind, entries in self.entries.items()}
        for kind, entries in self.entries.items():
            for index, shingles in enumerate(entries):
                for token in self.prefix(shingles, kind):
                    self.postings[kind][token].append(index)
        self.matches_field = lru_cache(maxsize=65536)(self._matches_field)

    def prefix(self, shingles, kind):
        return sorted(shingles, key=lambda token: (self.frequency[kind].get(token, 0), token))[
            :len(shingles) - math.ceil(THRESHOLD * len(shingles)) + 1]

    def matches(self, row):
        for field in FIELDS:
            if self.matches_field(sig(row[field]), "query" if field == "query" else "passage"):
                return True
        return False

    def _matches_field(self, text, kind):
        shingles = hashes(text, kind)
        candidates = {i for token in self.prefix(shingles, kind) for i in self.postings[kind].get(token, ())}
        for index in candidates:
            other = self.entries[kind][index]
            if min(len(shingles), len(other)) < THRESHOLD * max(len(shingles), len(other)):
                continue
            if len(shingles & other) >= THRESHOLD * len(shingles | other):
                return True
        return False


def fingerprint_fields(row):
    return tuple(sig(row[field]) for field in FIELDS)


def inventory(rows):
    normalized = [fingerprint_fields(row) for row in rows]
    columns = [Counter(row[i] for row in normalized) for i in range(3)]
    positive, negative = defaultdict(set), defaultdict(set)
    for q, p, n in normalized:
        positive[q].add(p)
        negative[q].add(n)
    return {
        "rows": len(rows), **{f"unique_{field}": len(column) for field, column in zip(FIELDS, columns)},
        "duplicate_triplets": len(rows) - len(set(normalized)),
        "repeated_{field}_counts": {field: {"repeated_types": sum(v > 1 for v in col.values()),
                                           "max_occurrences": max(col.values(), default=0)}
                                    for field, col in zip(FIELDS, columns)},
        "multi_positive_questions": sum(len(v) > 1 for v in positive.values()),
        "questions_with_label_conflict": sum(bool(v & negative[q]) for q, v in positive.items()),
        "passage_types_in_both_roles": len(columns[1].keys() & columns[2].keys()),
        "shards": dict(Counter(row.get("source", {}).get("shard", "original_D16") for row in rows)),
    }


def split_pools(base, old_validation, acquired, targets, dev_target, seed):
    seen = {fingerprint_fields(row) for row in base + old_validation}
    clean, duplicated = [], 0
    for row in acquired:
        key = fingerprint_fields(row)
        if key in seen:
            duplicated += 1
        else:
            seen.add(key)
            clean.append(row)
    rows = base + old_validation + clean
    base_end, raw_start = len(base), len(base) + len(old_validation)
    components = build_groups(rows)
    size_histogram = dict(sorted(Counter(map(len, components)).items()))
    candidates, dev_candidates = [], []
    excluded = Counter()
    for group in components:
        additions = [rows[i] for i in group if i >= raw_start]
        if not additions:
            continue
        if any(base_end <= i < raw_start for i in group):
            excluded["old_validation_exact_component"] += len(additions)
            continue
        touched_base = any(i < base_end for i in group)
        candidates.append((additions, touched_base))
        if not touched_base:
            dev_candidates.append(additions)

    rng = random.Random(seed)
    rng.shuffle(dev_candidates)
    frozen_dev = []
    dev_ids = set()
    historical = NearIndex(base + old_validation)
    for group in dev_candidates:
        if len(frozen_dev) + len(group) <= dev_target and not any(historical.matches(row) for row in group):
            frozen_dev.extend(group)
            dev_ids.add(id(group))
            if len(frozen_dev) == dev_target:
                break
    del historical
    if len(frozen_dev) < dev_target * .9:
        raise ValueError("Could not freeze enough expansion development rows without crossing components")
    near = NearIndex(old_validation + frozen_dev)
    eligible = []
    for group, _ in candidates:
        if id(group) in dev_ids:
            excluded["reserved_expansion_development"] += len(group)
        elif any(near.matches(row) for row in group):
            excluded["protected_near_component"] += len(group)
        else:
            eligible.append(group)
    rng.shuffle(eligible)
    pool = list(base)
    artifacts = {}
    for target in targets:
        # Existing D16 always remains an identical prefix.
        if target == len(base):
            artifacts[target] = list(base)
            continue
        remainder = []
        for group in eligible:
            if len(pool) + len(group) <= target:
                pool.extend(group)
            else:
                remainder.append(group)
        eligible = remainder
        artifacts[target] = pool.copy()
    return artifacts, frozen_dev, {"normalized_duplicates_excluded": duplicated, "exclusions": dict(excluded),
                                    "component_size_histogram": size_histogram,
                                    "unallocated": sum(map(len, eligible)), "near_threshold": THRESHOLD,
                                    "max_component": max(map(len, components))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarantine", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    plan = json.loads(SOURCE_PLAN.read_text(encoding="utf-8"))
    quarantine = workdir(args.quarantine)
    acquisition = json.loads((quarantine / "inventory.json").read_text(encoding="utf-8"))
    source = research_file(quarantine, "quarantine.jsonl")
    if acquisition["revision"] != plan["revision"] or acquisition["quarantine_sha256"] != sha(source):
        raise ValueError("Quarantine manifest mismatch")
    started = time.perf_counter()
    with source.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    base, old_val = read_split(TRAIN), read_split(VALIDATION)
    targets, dev, audit = split_pools(base, old_val, rows, plan["development_targets"],
                                       plan["expansion_development_rows_target"], plan["seed"])
    out = workdir(args.run)
    out.mkdir(parents=True, exist_ok=False)
    data = {}
    for name, items in [("development", dev), *[(f"D{k//1000}", v) for k, v in targets.items()]]:
        path = out / f"{name}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as file:
            for row in items:
                record = {key: row[key] for key in FIELDS}
                if row.get("source"):
                    record["source"] = row["source"]
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        data[name] = inventory(items) | {"sha256": sha(path), "bytes": path.stat().st_size,
                                        "added_to_D16": max(0, len(items) - len(base))}
    from scripts.benchmark_retrieval_phase1a import TOKENIZER
    publish_json(out / "manifest.json", {"status": "expansion_development_only",
                 "original_heldout_exclusion": "unverified", "datasets": data, "audit": audit,
                 "quarantine": args.quarantine, "source_revision": plan["revision"], "seed": plan["seed"],
                 "tokenizer_sha256": sha(TOKENIZER), "D16_reference_sha256": sha(TRAIN),
                 "old_validation_sha256": sha(VALIDATION), "seconds": time.perf_counter()-started})
    print({k: v["rows"] for k, v in data.items()})


if __name__ == "__main__":
    main()
