"""Bounded French-only Parquet acquisition into a research quarantine."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
import re
import shutil
import time

import httpx
import pyarrow.parquet as pq

from scripts.prepare_mmarco_v2 import FIELDS, sig

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PLAN = ROOT / "reports/phase5c/source-plan.json"


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def validate_plan(plan):
    if (plan["repository"] != "unicamp-dl/mmarco" or not re.fullmatch(r"[0-9a-f]{40}", plan["revision"])
            or plan["configuration"] != "french" or plan["split"] != "train"
            or len(plan["shards"]) != 1):
        raise ValueError("Expected one immutable French mMARCO train shard")
    shard, = plan["shards"]
    if (not re.fullmatch(r"french/(?:partial/)?train/\d+\.parquet", shard["path"])
            or not re.fullmatch(r"[0-9a-f]{64}", shard["sha256"])
            or not 0 < shard["bytes"] <= plan["max_transfer_bytes"]
            or plan["sample_rows"] < 1):
        raise ValueError("Invalid pinned shard or transfer budget")
    return shard


def workdir(name):
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Use a simple name inside data/research/v5c")
    root = ROOT / "data/research/v5c"
    path = root / name
    if path.resolve() != path or root.resolve() != root:
        raise ValueError("Research paths must not be redirected")
    return path


def research_file(directory, name):
    if Path(name).name != name:
        raise ValueError("Research files require a local basename")
    path = directory / name
    if path.resolve() != path.absolute():
        raise ValueError("Research files must not be redirected")
    return path


def publish_json(path, payload):
    with path.open("x", encoding="utf-8") as target:
        json.dump(payload, target, ensure_ascii=False, indent=2)


def fetch(directory, plan, client):
    shard = validate_plan(plan)
    final, partial = (research_file(directory, name) for name in ("train.parquet", "train.parquet.partial"))
    if final.exists():
        if final.stat().st_size != shard["bytes"] or sha(final) != shard["sha256"]:
            raise ValueError("Pinned shard checksum mismatch")
        return final, 0
    start = partial.stat().st_size if partial.exists() else 0
    if start > shard["bytes"]:
        raise ValueError("Partial download exceeds pinned size")
    if start < shard["bytes"]:
        url = f'https://huggingface.co/datasets/{plan["repository"]}/resolve/{plan["revision"]}/{shard["path"]}'
        headers = {"Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            expected_range = f"bytes {start}-{shard['bytes']-1}/{shard['bytes']}"
            if start and (response.status_code != 206 or response.headers.get("Content-Range") != expected_range):
                raise ValueError("Remote did not honor the pinned resume range")
            received = start
            with partial.open("ab") as output:
                for block in response.iter_bytes(1024 * 1024):
                    if received + len(block) > shard["bytes"]:
                        raise ValueError("Remote response exceeds transfer bound")
                    output.write(block)
                    received += len(block)
                output.flush()
                os.fsync(output.fileno())
    if partial.stat().st_size != shard["bytes"] or sha(partial) != shard["sha256"]:
        raise ValueError("Partial or invalid shard; it was not published")
    partial.rename(final)
    return final, shard["bytes"] - start


def sample_rows(path, plan):
    shard = validate_plan(plan)
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    selected = set(random.Random(plan["seed"]).sample(range(total), min(plan["sample_rows"], total)))
    count = 0
    for batch in parquet.iter_batches(batch_size=2048, columns=list(FIELDS)):
        for row in batch.to_pylist():
            i = count
            count += 1
            if i in selected:
                provenance = {"repository": plan["repository"], "revision": plan["revision"],
                              "shard": shard["path"], "row_ordinal": i}
                if (any(not sig(row[k]) or "\ufffd" in row[k] for k in FIELDS)
                        or sig(row["positive"]) == sig(row["negative"])):
                    yield {"source": provenance, "invalid": True}
                else:
                    yield row | {"source": provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan = json.loads(SOURCE_PLAN.read_text(encoding="utf-8"))
    shard = validate_plan(plan)
    directory = workdir(args.run)
    directory.mkdir(parents=True, exist_ok=args.resume)
    begin = time.perf_counter()
    inventory = directory / "inventory.json"
    if inventory.exists():
        raise FileExistsError("Acquisition is complete and immutable")
    stamp = directory / "plan.json"
    if not stamp.exists():
        publish_json(stamp, plan)
    elif json.loads(stamp.read_text()) != plan:
        raise ValueError("Pinned acquisition plan changed")
    if shutil.disk_usage(directory).free < plan["minimum_free_bytes"]:
        raise OSError("Insufficient free space")
    with httpx.Client(trust_env=False, follow_redirects=True, timeout=45) as client:
        parquet, transferred = fetch(directory, plan, client)
    elapsed = time.perf_counter() - begin
    raw, partial = (research_file(directory, name) for name in ("quarantine.jsonl", "quarantine.partial"))
    recovered = raw.exists()
    accepted, invalid = 0, 0
    if recovered:
        with raw.open(encoding="utf-8") as records:
            accepted = sum(1 for _ in records)
        invalid = min(plan["sample_rows"], pq.ParquetFile(parquet).metadata.num_rows) - accepted
    else:
        with partial.open("w", encoding="utf-8", newline="\n") as output:
            for row in sample_rows(parquet, plan):
                if row.get("invalid"):
                    invalid += 1
                    continue
                encoded = json.dumps(row, ensure_ascii=False) + "\n"
                output.write(encoded)
                accepted += 1
                if accepted % 1024 == 0 and output.tell() + shard["bytes"] > plan["max_workspace_bytes"]:
                    raise OSError("Research acquisition storage budget exhausted")
            output.flush()
            os.fsync(output.fileno())
        partial.rename(raw)
    report = {"status": "quarantined", "boundary": plan["boundary"], "shard": shard,
              "revision": plan["revision"], "shard_rows": pq.ParquetFile(parquet).metadata.num_rows,
              "valid_rows": accepted, "invalid_rows": invalid, "bytes_transferred_this_run": transferred,
              "parquet_seconds_this_run": elapsed, "total_seconds_this_run": time.perf_counter() - begin,
              "quarantine_sha256": sha(raw), "quarantine_bytes": raw.stat().st_size,
              "recovered_parse": recovered}
    publish_json(inventory, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
