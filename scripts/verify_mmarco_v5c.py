"""Independently recheck published research pools before a trainer can open them."""
import argparse
import json

from scripts.acquire_mmarco_v5c import publish_json, research_file, sha, workdir
from scripts.prepare_mmarco_v5c import NearIndex, fingerprint_fields
from scripts.prepare_mmarco_v2 import FIELDS
from scripts.v5_common import TRAIN, VALIDATION, read_split


def records(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def keys(rows):
    queries, passages = set(), set()
    for row in rows:
        q, p, n = fingerprint_fields(row)
        queries.add(q)
        passages.update((p, n))
    return queries, passages


def overlap(a, b):
    return [len(x & y) for x, y in zip(a, b)]


def verify(directory):
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    base, old = read_split(TRAIN), read_split(VALIDATION)
    dev = list(records(research_file(directory, "development.jsonl")))
    dev_keys, old_keys = keys(dev), keys(old)
    dev_near, old_near = NearIndex(dev), NearIndex(old)
    if any(overlap(dev_keys, old_keys)) or any(old_near.matches(row) for row in dev):
        raise ValueError("Expansion development overlaps historical validation")
    names = ("D16", "D50", "D100", "development")
    for name in names:
        if sha(research_file(directory, name + ".jsonl")) != manifest["datasets"][name]["sha256"]:
            raise ValueError("Dataset mismatch")
    previous = None
    report = {}
    for name in names[:-1]:
        rows = list(records(directory / (name + ".jsonl")))
        if len(rows) != manifest["datasets"][name]["rows"] or len(rows) < len(base):
            raise ValueError("Dataset row count mismatch")
        if any(any(a[key] != b[key] for key in FIELDS) for a, b in zip(rows[:len(base)], base)):
            raise ValueError("D16 prefix differs from original")
        if previous and rows[:len(previous)] != previous:
            raise ValueError("Research pools are not nested")
        exact, near = overlap(dev_keys, keys(rows)), sum(dev_near.matches(row) for row in rows)
        additions = rows[len(base):]
        historical_exact = overlap(old_keys, keys(rows))
        historical_near_new = sum(old_near.matches(row) for row in additions)
        if any(exact) or near or any(historical_exact) or historical_near_new:
            raise ValueError("Protected development boundary failed")
        report[name] = {"expansion_exact_query_passage_overlap": exact, "expansion_near_matching_rows": near,
                        "historical_exact_query_passage_overlap": historical_exact,
                        "historical_near_matching_added_rows": historical_near_new}
        previous = rows
    return {"status": "passed", "manifest_sha256": sha(path), "checks": report,
            "legacy_D16_historical_near_matching_rows": sum(old_near.matches(row) for row in base),
            "original_heldout_exclusion": "unverified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    directory = workdir(args.dataset)
    report = verify(directory)
    publish_json(directory / "boundary-verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
