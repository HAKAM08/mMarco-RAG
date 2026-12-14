"""Bounded continuation experiment. Production model and data are read-only."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import random
import re
import signal
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_retrieval_phase1a import (
    DEFAULT, ROOT, TOKENIZER, VALIDATION, environment, file_digest, peak_process_memory,
    validation_fixture, write_result,
)
from scripts.train_v3_experiment import label_map, multi_positive_loss
from scripts.v5_common import TRAIN, FIELDS, Tokens, batch_order, data, deduplicated_loss, embed, load_model, masks, metrics, rank


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def load_resume(path, model, optimizer, config, identity):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["config"] != config or saved["identity"] != identity:
        raise ValueError("Resume requires identical training configuration and pinned inputs")
    model.load_state_dict(saved["state_dict"])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    random.setstate(saved["python_rng"])
    return saved


def describe(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std()),
            "p05": float(np.quantile(values, .05)), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95))}


@torch.inference_mode()
def evaluate(model, tokens, validation, fixture, batch_size, *, effective_rank=False):
    queries, corpus, ids, gold, _ = fixture
    model.eval()
    labels = label_map(validation)
    projected = []
    hook = model.projection.register_forward_hook(
        lambda module, inputs, output: projected.extend(torch.linalg.vector_norm(output, dim=1).tolist()))
    try:
        passages = embed(model, tokens, corpus)
        query_vectors = embed(model, tokens, queries)
    finally:
        hook.remove()
    positive, negative, total = [], [], 0.
    for start in range(0, len(validation), batch_size):
        rows = validation[start:start + batch_size]
        q, p, n = [model(*batch) for batch in tokens.triplets(rows)]
        loss, _ = multi_positive_loss(q, p, n, None, rows, labels, .1, 1.)
        total += loss.item() * len(rows)
        positive.extend((q * p).sum(dim=1).tolist())
        negative.extend((q * n).sum(dim=1).tolist())
    pairwise = query_vectors @ query_vectors.T
    off_diagonal = pairwise[np.triu_indices(len(query_vectors), k=1)]
    result = {
        "retrieval": metrics(rank(query_vectors, passages, ids), gold),
        "historical_validation_loss": total / len(validation),
        "positive_cosine": describe(positive), "negative_cosine": describe(negative),
        "cosine_margin": float(np.mean(positive) - np.mean(negative)),
        "own_positive_above_negative": float(np.mean(np.asarray(positive) > np.asarray(negative))),
        "pre_normalization_norm": describe(projected),
        "query_dimension_variance": describe(query_vectors.var(axis=0)),
        "query_pairwise_cosine": describe(off_diagonal),
        "validation_cosines": {"positive": positive, "negative": negative},
    }
    if effective_rank:
        centered = query_vectors - query_vectors.mean(axis=0)
        spectrum = np.linalg.eigvalsh(centered.T @ centered).clip(min=0)
        spectrum = spectrum[spectrum > 1e-12]
        if len(spectrum):
            probabilities = spectrum / spectrum.sum()
            result["effective_query_rank"] = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
        else:
            result["effective_query_rank"] = 0.
    return result


def run(args):
    research = getattr(args, "research_phase", "v5")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train, validation = data()
    labels = label_map(train)
    model, initial = load_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    config = {key: getattr(args, key) for key in
              ("arm", "seed", "batch_size", "threads", "learning_rate", "temperature", "epochs", "patience")}
    config.update({"weight_decay": .01, "gradient_clip": 1., "scheduler": None,
                   "negative_sampling": "annotated explicit and in-batch; no mined data",
                   "objective": "historical_v3" if args.arm == "A" else "eligible_passage_logmeanexp"})
    identity = {"train_sha256": file_digest(TRAIN), "validation_sha256": file_digest(VALIDATION),
                "initialization_sha256": file_digest(DEFAULT), "tokenizer_sha256": file_digest(TOKENIZER)}
    sequence_cap = getattr(args, "sequence_cap", initial["max_length"])
    if research == "v5b":
        config.update(sequence_cap=sequence_cap, pooling="length-masked mean")
    directory = ROOT / "checkpoints" / research / args.run_id
    directory.mkdir(parents=True, exist_ok=args.resume)
    last = directory / "resume.pt"
    tokens = Tokens(sequence_cap)
    tokens.add(row[key] for row in train + validation for key in FIELDS)
    fixture = validation_fixture(validation, 42, 300)
    batches = (len(train) + args.batch_size - 1) // args.batch_size
    target = min(args.max_steps or args.epochs * batches, args.epochs * batches)
    software = environment()
    state = {"step": 0, "history": [], "best_score": None, "bad_epochs": 0,
             "training_seconds": 0., "epoch_running": {}}
    if args.resume:
        saved = load_resume(last, model, optimizer, config, identity)
        state = saved["progress"]
    if state["step"] >= target:
        raise ValueError("The requested update budget has already been reached")
    if not state["history"]:
        state["history"].append({"step": 0, "validation": evaluate(model, tokens, validation, fixture, args.batch_size)})
    stop = False

    def on_interrupt(_signal, _frame):
        nonlocal stop
        stop = True

    def save(path):
        payload = {"state_dict": model.state_dict(), "model_args": initial["model_args"],
                     "max_length": sequence_cap, "tokenizer_sha256": identity["tokenizer_sha256"],
                     "optimizer": optimizer.state_dict(), "scheduler": None,
                     "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                     "config": config, "identity": identity, "software": software, "progress": state}
        if research == "v5b":
            from scripts.v5b_common import research_manifest
            payload["embedding"] = research_manifest(payload).record()
        atomic_save(payload, path)

    signal.signal(signal.SIGINT, on_interrupt)
    status = "budget_completed"
    model.train()
    current_epoch = -1
    totals = defaultdict(float, state["epoch_running"])
    started = perf_counter()
    while state["step"] < target and not stop:
        index = state["step"]
        epoch, batch = divmod(index, batches)
        if current_epoch != epoch:
            order = batch_order(len(train), args.seed, epoch)
            current_epoch = epoch
        rows = [train[i] for i in order[batch * args.batch_size:(batch + 1) * args.batch_size]]
        q, p, n = [model(*inputs) for inputs in tokens.triplets(rows)]
        positives, allowed, signatures = masks(rows, labels)
        if args.arm == "A":
            loss, _ = multi_positive_loss(q, p, n, None, rows, labels, args.temperature, 1.)
        else:
            loss = deduplicated_loss(q, p, n, positives, allowed, signatures, args.temperature)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss; last periodic checkpoint was preserved")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        totals["loss"] += loss.item() * len(rows)
        totals["examples"] += len(rows)
        totals["gradient_norm"] += grad.item()
        totals["positive_cosine"] += (q.detach() * p.detach()).sum().item()
        totals["negative_cosine"] += (q.detach() * n.detach()).sum().item()
        totals["candidate_pairs"] += allowed.numel()
        totals["masked_known_positive_negative_columns"] += (~allowed).sum().item()
        totals["labeled_positive_pairs"] += positives.sum().item()
        totals["updates"] += 1
        state["step"] += 1
        state["epoch_running"] = dict(totals)
        if state["step"] % batches == 0 or state["step"] == target:
            seconds = perf_counter() - started
            state["training_seconds"] += seconds
            totals["seconds"] += seconds
            state["epoch_running"] = dict(totals)
            valid_n = totals["candidate_pairs"] - totals["labeled_positive_pairs"]
            validation_result = evaluate(model, tokens, validation, fixture, args.batch_size)
            state["history"].append({
                "step": state["step"], "epoch": (state["step"] + batches - 1) // batches,
                "complete_epoch": state["step"] % batches == 0,
                "train_loss": totals["loss"] / totals["examples"],
                "preclip_gradient_mean": totals["gradient_norm"] / totals["updates"],
                "train_positive_cosine": totals["positive_cosine"] / totals["examples"],
                "train_negative_cosine": totals["negative_cosine"] / totals["examples"],
                "masked_negative_fraction": totals["masked_known_positive_negative_columns"] / valid_n,
                "valid_negative_fraction": 1 - totals["masked_known_positive_negative_columns"] / valid_n,
                "epoch_seconds": totals["seconds"], "examples_per_second": totals["examples"] / totals["seconds"],
                "learning_rate": args.learning_rate, "examples": totals["examples"], "validation": validation_result,
            })
            scores = validation_result["retrieval"]
            score = [scores[key] for key in ("Recall@5", "MRR@10", "nDCG@10")]
            if state["best_score"] is None or score > state["best_score"]:
                state["best_score"], state["bad_epochs"] = score, 0
                save(directory / "best.pt")
            else:
                state["bad_epochs"] += 1
            if state["step"] % batches == 0:
                totals.clear()
                state["epoch_running"] = {}
            started = perf_counter()
            model.train()
            if state["bad_epochs"] >= args.patience:
                status = "early_stopped"
                break
        if state["step"] % args.save_every == 0 or stop:
            seconds = perf_counter() - started
            state["training_seconds"] += seconds
            totals["seconds"] += seconds
            state["epoch_running"] = dict(totals)
            save(last)
            started = perf_counter()
            print(f"{args.run_id}: {state['step']}/{target} updates, loss={loss.item():.4f}", flush=True)
    if stop:
        status = "interrupted"
    if not any(item["step"] == state["step"] for item in state["history"]):
        seconds = perf_counter() - started
        state["training_seconds"] += seconds
        totals["seconds"] += seconds
        state["epoch_running"] = dict(totals)
    save(last)
    endpoint = directory / "endpoint.pt"
    if research == "v5b" and status == "budget_completed":
        if endpoint.exists():
            raise FileExistsError("Fixed endpoint already exists")
        save(endpoint)
    report_dir = ROOT / "reports" / ("phase5b" if research == "v5b" else "phase5a")
    report_dir.mkdir(parents=True, exist_ok=True)
    write_result(report_dir / f"{args.run_id}-{state['step']}-{status}.json", {
        "status": status, "run_id": args.run_id, "config": config, "identity": identity,
        "software": software, "target_steps": target, "steps_per_epoch": batches,
        "memory": peak_process_memory(), "progress": state,
        "best_checkpoint_sha256": file_digest(directory / "best.pt") if (directory / "best.pt").exists() else None,
        "resume_checkpoint_sha256": file_digest(last),
        **({"endpoint_checkpoint_sha256": file_digest(endpoint)} if endpoint.exists() else {}),
    })
    print(f"{args.run_id}: {status}, {state['training_seconds']:.2f}s in training", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("A", "B"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=.1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", args.run_id) or args.batch_size < 2
            or min(args.threads, args.epochs, args.save_every, args.patience) < 1
            or args.max_steps is not None and args.max_steps < 1
            or any(not np.isfinite(value) or value <= 0 for value in (args.temperature, args.learning_rate))):
        parser.error("Invalid run identity or training bounds")
    run(args)


if __name__ == "__main__":
    main()
