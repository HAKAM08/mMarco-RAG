"""Run verified expansion-development comparisons with a compact mmap cache."""
import argparse
from collections import defaultdict
from hashlib import blake2b
import json
from pathlib import Path
import random
import re
import signal
from time import perf_counter

import numpy as np
import torch

from scripts.acquire_mmarco_v5c import publish_json, research_file, sha, workdir
from scripts.benchmark_retrieval_phase1a import DEFAULT, ROOT, TOKENIZER, environment, peak_process_memory, validation_fixture
from scripts.prepare_mmarco_v2 import FIELDS, sig
from scripts.train_embedding_v5 import atomic_save, evaluate, load_resume
from scripts.train_v3_experiment import multi_positive_loss
from scripts.v5_common import Tokens, batch_order, load_model
from scripts.v5b_common import research_manifest

PLAN = ROOT / "reports/phase5c/training-plan.json"


def row_keys(row):
    return [blake2b(sig(row[key]).encode(), digest_size=16).hexdigest().encode() for key in FIELDS]


def checked_paths(directory, pool):
    if pool not in ("D16", "D50", "D100"):
        raise ValueError("Only frozen D16, D50 and D100 pools are supported")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    train, dev = (research_file(directory, name) for name in (pool + ".jsonl", "development.jsonl"))
    train_sha, dev_sha = sha(train), sha(dev)
    if (manifest["status"] != "expansion_development_only" or train_sha != manifest["datasets"][pool]["sha256"]
            or dev_sha != manifest["datasets"]["development"]["sha256"]
            or manifest["tokenizer_sha256"] != sha(TOKENIZER)):
        raise ValueError("Frozen dataset or tokenizer fingerprint mismatch")
    review = json.loads((directory / "boundary-verification.json").read_text(encoding="utf-8"))
    if (review["status"] != "passed" or review["manifest_sha256"] != sha(directory / "manifest.json")
            or manifest["datasets"][pool]["rows"] <= 0
            or pool != "D16" and manifest["datasets"][pool]["added_to_D16"] == 0):
        raise ValueError("No independently checked expansion-development boundary or added data")
    return train, dev, manifest


class CachedTriplets:
    """Row-major token IDs, flattened offset table and 128-bit normalized text IDs."""
    def __init__(self, directory, source, count):
        stamp = directory / "cache.json"
        identity = {"dataset": sha(source), "tokenizer": sha(TOKENIZER), "count": count, "cap": 192,
                    "format": "uint16-le-v1"}
        self.build_seconds = 0.
        if not stamp.exists():
            started = perf_counter()
            directory.mkdir(parents=True, exist_ok=True)
            tokenizer = Tokens(192)
            offsets = np.lib.format.open_memmap(directory / "offsets.npy", "w+", np.uint64, (count * 3 + 1,))
            keys = np.lib.format.open_memmap(directory / "keys.npy", "w+", "S32", (count, 3))
            offsets[0] = 0
            with source.open(encoding="utf-8") as rows, (directory / "tokens.bin").open("wb") as output:
                position = 0
                for start in range(0, count, 512):
                    group = [json.loads(rows.readline()) for _ in range(min(512, count-start))]
                    keys[start:start+len(group)] = [row_keys(row) for row in group]
                    encoded = tokenizer.tokenizer.encode_batch([row[k] for row in group for k in FIELDS],
                                                               add_special_tokens=False)
                    for index, item in enumerate(encoded, start=start*3+1):
                        seq = np.asarray(item.ids[:192] or [tokenizer.unk], dtype="<u2")
                        output.write(seq.tobytes())
                        position += len(seq)
                        offsets[index] = position
                if rows.readline():
                    raise ValueError("Unexpected extra rows")
                output.flush()
            offsets.flush()
            keys.flush()
            del keys, offsets
            publish_json(stamp, identity | {"files": {name: sha(directory / name)
                                                      for name in ("offsets.npy", "keys.npy", "tokens.bin")}})
            self.build_seconds = perf_counter() - started
        frozen = json.loads(stamp.read_text())
        if any(frozen.get(k) != v for k, v in identity.items()) or any(
                sha(directory / name) != frozen["files"][name] for name in ("offsets.npy", "keys.npy", "tokens.bin")):
            raise ValueError("Token cache identity changed")
        self.offsets = np.load(directory / "offsets.npy", mmap_mode="r")
        self.keys = np.load(directory / "keys.npy", mmap_mode="r")
        self.tokens = np.memmap(directory / "tokens.bin", dtype="<u2", mode="r")
        self.labels = defaultdict(set)
        for q, p, _ in self.keys:
            self.labels[q.decode()].add(p.decode())

    def batch(self, indices):
        output = []
        for field in range(3):
            sequences = [torch.from_numpy(self.tokens[self.offsets[3*i+field]:self.offsets[3*i+field+1]].astype(np.int64))
                         for i in indices]
            output.append((torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0),
                           torch.tensor([len(seq) for seq in sequences], dtype=torch.long)))
        rows = [{key: signature.decode() for key, signature in zip(FIELDS, self.keys[i])} for i in indices]
        return output, rows


def run(args):
    train, dev, manifest = checked_paths(workdir(args.dataset), args.pool)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if args.seed not in plan["seeds"] or not 0 < args.steps <= plan["max_steps"]:
        raise ValueError("Seed or updates outside the experiment limit")
    config = plan["training"] | {"seed": args.seed, "pool": args.pool, "budget": args.steps}
    if args.evaluate_every:
        config["evaluate_every"] = args.evaluate_every
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = ROOT / "checkpoints/v5c" / args.run_id
    if out.resolve() != out:
        raise ValueError("Research checkpoint paths must not be redirected")
    out.mkdir(parents=True, exist_ok=args.resume)
    if (out / "endpoint.pt").exists():
        raise FileExistsError("Completed checkpoint is immutable")
    model, initial = load_model()
    identity = {"initialization": sha(DEFAULT), "tokenizer": sha(TOKENIZER),
                "dataset": sha(train), "development": sha(dev), "revision": manifest["source_revision"],
                "plan": sha(PLAN), "original_heldout_exclusion": "unverified"}
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=.01)
    count = manifest["datasets"][args.pool]["rows"]
    cached = CachedTriplets(workdir(args.dataset) / ("cache-" + args.pool), train, count)
    progress = {"step": 0, "examples": 0, "unique_examples": 0, "D16_examples": 0, "new_examples": 0,
                "loss": 0., "grad": 0., "positive_cosine": 0., "negative_cosine": 0.,
                "training_seconds": 0., "data_seconds": 0., "known_positive_n_masked": 0,
                "duplicate_columns": 0, "history": []}
    consumed = bytearray(count)
    if args.resume:
        saved = load_resume(out / "resume.pt", model, optimizer, config, identity)
        progress, consumed = saved["progress"], bytearray(saved["consumed"])
    software = environment()
    stop = False

    def interrupted(*_):
        nonlocal stop
        stop = True

    def save(path):
        payload = {"state_dict": model.state_dict(), "model_args": initial["model_args"],
                   "max_length": 192, "tokenizer_sha256": identity["tokenizer"], "optimizer": optimizer.state_dict(),
                   "config": config, "identity": identity, "progress": progress, "consumed": bytes(consumed),
                   "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(), "software": software}
        payload["embedding"] = research_manifest(payload).record()
        atomic_save(payload, path)

    signal.signal(signal.SIGINT, interrupted)
    batch_size = config["batch_size"]
    batches = (count + batch_size - 1) // batch_size
    epoch = -1
    model.train()

    def validate():
        with dev.open(encoding="utf-8") as file:
            validation = [json.loads(line) for line in file]
        result = evaluate(model, Tokens(192), validation, validation_fixture(validation, 42, 300), 16)
        score = [result["retrieval"][name] for name in ("Recall@5", "MRR@10", "nDCG@10")]
        progress.setdefault("validation_history", []).append({"step": progress["step"], "score": score})
        return result, score
    while progress["step"] < args.steps and not stop:
        began = perf_counter()
        next_epoch, batch = divmod(progress["step"], batches)
        if epoch != next_epoch:
            order = batch_order(count, args.seed, next_epoch)
            epoch = next_epoch
        indices = order[batch*batch_size:(batch+1)*batch_size]
        inputs, rows = cached.batch(indices)
        prepared = perf_counter()
        q, p, n = (model(*value) for value in inputs)
        loss, _ = multi_positive_loss(q, p, n, None, rows, cached.labels, .1, 1.)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            progress["positive_cosine"] += (q*p).sum().item()
            progress["negative_cosine"] += (q*n).sum().item()
        signatures = [r[k] for k in ("positive", "negative") for r in rows]
        progress["duplicate_columns"] += len(signatures) - len(set(signatures))
        progress["known_positive_n_masked"] += sum(
            other["negative"] in cached.labels[row["query"]] for row in rows for other in rows)
        new = sum(i >= 16000 for i in indices)
        progress["new_examples"] += new
        progress["D16_examples"] += len(indices)-new
        progress["unique_examples"] += sum(not consumed[i] for i in indices)
        for i in indices:
            consumed[i] = 1
        progress["examples"] += len(indices)
        progress["loss"] += loss.item() * len(indices)
        progress["grad"] += grad.item()
        progress["step"] += 1
        progress["data_seconds"] += prepared - began
        progress["training_seconds"] += perf_counter() - began
        if progress["step"] % 25 == 0 or stop:
            progress["history"].append({"step": progress["step"], "examples": progress["examples"],
                                        "cumulative_loss_mean": progress["loss"]/progress["examples"]})
            save(out / "resume.pt")
            print(args.run_id, progress["step"], "/", args.steps, flush=True)
        if (args.evaluate_every and progress["step"] % args.evaluate_every == 0
                and progress["step"] < args.steps and not stop):
            progress["validation"], score = validate()
            if score > progress.get("best_score", []):
                progress["best_score"] = score
                save(out / "best.pt")
            save(out / "resume.pt")
            model.train()
    save(out / "resume.pt")
    status = "interrupted" if stop else "budget_completed"
    if not stop:
        progress["validation"], score = validate()
        if score > progress.get("best_score", []):
            progress["best_score"] = score
            save(out / "best.pt")
        for name in ("endpoint.pt", "resume.pt"):
            save(out / name)
    ledger = ROOT / "reports/phase5c" / f"{args.run_id}-{progress['step']}-{status}.json"
    publish_json(ledger, {"status": status, "config": config, "identity": identity, "progress": progress,
                         "software": software, "memory": peak_process_memory(), "cache_seconds": cached.build_seconds,
                         "dataset_rows": count, "coverage": progress["unique_examples"] / count,
                         "effective_epochs": progress["examples"] / count,
                         "endpoint_sha256": sha(out / "endpoint.pt") if not stop else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--evaluate-every", type=int, default=0,
                        help="Optional diagnostic validation cadence, disabled for the frozen primary runs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run_id) or args.evaluate_every < 0:
        parser.error("Use a simple run ID")
    run(args)


if __name__ == "__main__":
    main()
