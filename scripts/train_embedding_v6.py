"""Train a matched scratch BiGRU or Transformer on frozen Phase 5C pools."""
import argparse
from collections import Counter
import json
import random
import re
import signal
from time import perf_counter

import torch

from scripts.acquire_mmarco_v5c import publish_json, sha, workdir
from scripts.benchmark_retrieval_phase1a import ROOT, TOKENIZER, environment, peak_process_memory, validation_fixture
from scripts.train_embedding_v5 import atomic_save, evaluate, load_resume
from scripts.train_embedding_v5c import CachedTriplets, checked_paths
from scripts.train_v3_experiment import multi_positive_loss
from scripts.v5_common import Tokens, batch_order
from scripts.v6_common import CONFIGS, MODELS, embedding_record, weight_digest
from scripts.verify_mmarco_v5c import records

REPORTS = ROOT / "reports/phase6"


def optimizer_update(model, optimizer, inputs, rows, labels, clock=perf_counter, *, objective=None):
    started = clock()
    optimizer.zero_grad(set_to_none=True)
    q, p, n = (model(*value) for value in inputs)
    if objective is None:
        loss, _ = multi_positive_loss(q, p, n, None, rows, labels, .1, 1.)
        diagnostic = {}
    else:
        loss, diagnostic = objective(q, p, n, rows, labels)
    forward = clock() - started
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    started = clock()
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    backward = clock() - started
    started = clock()
    optimizer.step()
    update = clock() - started
    with torch.no_grad():
        return {"loss": loss.item(), "grad": grad.item(), "forward_s": forward,
                "backward_s": backward, "optimizer_s": update,
                "pos_sum": (q*p).sum().item(), "neg_sum": (q*n).sum().item()} | diagnostic


@torch.inference_mode()
def fixed_fixture_scores(model, inputs, rows, labels):
    model.eval()
    q, p, n = (model(*value) for value in inputs)
    loss, _ = multi_positive_loss(q, p, n, None, rows, labels, .1, 1.)
    ranked = torch.argsort(q @ torch.cat((p, n)).T, dim=1, descending=True, stable=True)
    passages = [row[key] for key in ("positive", "negative") for row in rows]
    relevant = [labels[row["query"]] & set(passages) for row in rows]
    # Normalize coverage over distinct training passages even when candidates repeat.
    recall = sum(len({passages[j] for j in order[:5]} & gold)/len(gold)
                 for order, gold in zip(ranked.tolist(), relevant, strict=True))/len(rows)
    return {"loss": float(loss), "recall_at_5": recall,
            "positive_cosine": float((q*p).sum(dim=1).mean()),
            "negative_cosine": float((q*n).sum(dim=1).mean())}


def progress_point(progress, budget, rate):
    return {"step": progress["step"], "budget": budget, "examples": progress["examples"],
            "unique_examples": progress["unique_examples"], "seconds": progress["seconds"],
            "examples_per_second": progress["examples"] / max(progress["seconds"], 1e-9),
            "learning_rate": rate}


def run(args, *, continuation=None):
    process_started = perf_counter()
    pilot = args.stage in ("optimization", "throughput", "overfit")
    plan_path = (continuation["plan"] if continuation else
                 REPORTS / ("pilot-plan.json" if pilot else "training-plan.json"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not pilot and (args.lr != plan["learning_rate"] or args.dataset != plan["dataset"]
                      or args.batch_size != plan["batch_size"] or args.threads != plan["threads"]
                      or args.pool not in (plan["main_pool"], "D50")
                      or args.stage == "matched" and args.pool != plan["main_pool"]
                      or args.steps not in (1000, 3125, 6250)):
        raise ValueError("Main training must use the frozen optimizer, pool and declared budgets")
    train, dev, manifest = checked_paths(workdir(args.dataset), args.pool)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.init_seed)
    random.seed(args.init_seed)
    config = vars(args).copy()
    for key in ("resume", "run_id"):
        del config[key]
    config.update(temperature=.1, weight_decay=.01, clip=1., scheduler=None)
    model = (continuation["model"] if continuation else
             MODELS[args.architecture](**CONFIGS[args.architecture]))
    initialization_sha = weight_digest(model.state_dict())
    torch.manual_seed(args.dropout_seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config["weight_decay"])
    identity = {"dataset": sha(train), "development": sha(dev), "tokenizer": sha(TOKENIZER),
                "plan": sha(plan_path), "initial_weights": initialization_sha,
                "revision": manifest["source_revision"], "original_heldout_exclusion": "unverified"}
    count = manifest["datasets"][args.pool]["rows"]
    if continuation:
        identity.update(continuation["identity"])
    out = ROOT / ("checkpoints/v7" if continuation else "checkpoints/v6") / args.run_id
    if out.resolve() != out:
        raise ValueError("Checkpoint paths must stay inside the research directory")
    out.mkdir(parents=True, exist_ok=args.resume)
    if (out / "endpoint.pt").exists():
        raise FileExistsError("This fixed endpoint is complete")
    cache_start = perf_counter()
    cache = CachedTriplets(workdir(args.dataset) / ("cache-" + args.pool), train, count)
    cache_seconds = perf_counter() - cache_start
    progress = {"step": 0, "examples": 0, "unique_examples": 0, "D16_examples": 0, "seconds": 0.,
                "totals": {}, "history": [], "evaluations": []}
    consumed = bytearray(count)
    if args.resume:
        saved = load_resume(out / "resume.pt", model, optimizer, config, identity)
        progress, consumed = saved["progress"], bytearray(saved["consumed"])
    prior_wall = progress.get("wall_seconds", 0.)
    totals = Counter(progress["totals"])
    software = environment()
    parameter_count = sum(p.numel() for p in model.parameters())
    stop = False

    def on_interrupt(*_):
        nonlocal stop
        stop = True

    def save(name):
        progress["wall_seconds"] = prior_wall + perf_counter() - process_started
        weights = model.state_dict()
        payload = {"architecture": args.architecture, "initialization": "continuation" if continuation else "random",
                   "parameter_count": parameter_count,
                   "model_args": CONFIGS[args.architecture], "max_length": 192, "tokenizer_sha256": identity["tokenizer"],
                   "state_dict": weights, "optimizer": optimizer.state_dict(), "scheduler": None,
                   "config": config, "identity": identity, "progress": progress, "consumed": bytes(consumed),
                   "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(), "software": software,
                   "embedding": embedding_record(args.architecture, CONFIGS[args.architecture], weights,
                                                 identity["tokenizer"])}
        atomic_save(payload, out / name)

    signal.signal(signal.SIGINT, on_interrupt)
    if not args.resume:
        save("initial.pt")
        save("resume.pt")

    tokens = Tokens(192)
    dev_rows = list(records(dev)) if not pilot or args.stage == "throughput" else []
    fixture = validation_fixture(dev_rows, 42, 0) if dev_rows else None
    fixed = batch_order(count, args.order_seed, 0)[:args.batch_size]
    fixed_inputs, fixed_rows = cache.batch(fixed)

    def record_validation():
        start = perf_counter()
        value = evaluate(model, tokens, dev_rows, fixture, args.batch_size, effective_rank=True)
        score = [value["retrieval"][key] for key in ("Recall@5", "MRR@10", "nDCG@10")]
        progress["evaluations"].append(progress_point(progress, args.steps, args.lr) | {
            "validation": value, "validation_seconds": perf_counter() - start,
            "wall_seconds": prior_wall + perf_counter() - process_started})
        if progress["step"] and score > progress.get("best_score", []):
            progress["best_score"] = score
            save("best.pt")
        save("resume.pt")

    if not progress["step"] and "training_fixture_initial" not in progress:
        progress["training_fixture_initial"] = fixed_fixture_scores(model, fixed_inputs, fixed_rows, cache.labels)
        if continuation:
            progress["training_fixture_initial"].update(
                continuation["diagnostic"](model, fixed_inputs, fixed_rows, cache.labels, fixed))
    if fixture and not progress["evaluations"]:
        record_validation()
    batches = (count + args.batch_size - 1) // args.batch_size
    model.train()
    epoch = -1
    while progress["step"] < args.steps and not stop:
        started = perf_counter()
        next_epoch, batch = divmod(progress["step"], batches)
        if next_epoch != epoch:
            epoch = next_epoch
            order = batch_order(count, args.order_seed, epoch)
        indices = (fixed if args.stage in ("optimization", "overfit")
                   else order[batch*args.batch_size:(batch+1)*args.batch_size])
        inputs, rows = cache.batch(indices)
        loading = perf_counter() - started
        stats = (continuation["update"](model, optimizer, inputs, rows, cache.labels, indices)
                 if continuation else optimizer_update(model, optimizer, inputs, rows, cache.labels))
        totals.update(stats | {"batch_s": loading})
        progress["step"] += 1
        progress["examples"] += len(indices)
        progress["D16_examples"] += sum(i < 16000 for i in indices)
        progress["unique_examples"] += sum(not consumed[i] for i in indices)
        for i in indices:
            consumed[i] = 1
        progress["seconds"] += perf_counter() - started
        progress["totals"] = dict(totals)
        point = progress_point(progress, args.steps, args.lr) | stats
        progress["history"].append(point)
        if fixture and (progress["step"] % args.evaluate_every == 0 or progress["step"] == args.steps):
            record_validation()
            model.train()
        if progress["step"] % args.save_every == 0 or stop or progress["step"] == args.steps:
            save("resume.pt")
            remaining = progress["seconds"] / progress["step"] * (args.steps - progress["step"])
            print(f"{args.run_id} {progress['step']}/{args.steps} loss={stats['loss']:.4f} "
                  f"lr={args.lr:g} {point['examples_per_second']:.2f} examples/s "
                  f"elapsed={progress['seconds']:.1f}s ETA updates={remaining:.1f}s checkpoint={out / 'resume.pt'}",
                  flush=True)
    status = "interrupted" if stop else "budget_completed"
    if not stop:
        progress["training_fixture_final"] = fixed_fixture_scores(model, fixed_inputs, fixed_rows, cache.labels)
        if continuation:
            progress["training_fixture_final"].update(
                continuation["diagnostic"](model, fixed_inputs, fixed_rows, cache.labels, fixed))
        progress["final_weight_sha256"] = weight_digest(model.state_dict())
        save("endpoint.pt")
    save("resume.pt")
    reports = continuation["reports"] if continuation else REPORTS
    publish_json(reports / f"{args.run_id}-{progress['step']}-{status}.json", {
        "status": status, "run_id": args.run_id, "config": config, "identity": identity, "software": software,
        "parameter_count": parameter_count, "dataset_rows": count, "progress": progress,
        "cache_build_seconds": cache.build_seconds, "cache_open_seconds": cache_seconds,
        "memory": peak_process_memory(), "endpoint_sha256": sha(out / "endpoint.pt") if not stop else None,
    })
    return 130 if stop else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, choices=MODELS)
    parser.add_argument("--dataset", default="frozen-pools")
    parser.add_argument("--pool", choices=("D16", "D50", "D100"), default="D100")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("optimization", "throughput", "overfit", "matched", "full"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--init-seed", type=int, default=44)
    parser.add_argument("--order-seed", type=int, default=4242)
    parser.add_argument("--dropout-seed", type=int, default=1044)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--evaluate-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (not re.fullmatch("[A-Za-z0-9_-]{1,64}", args.run_id) or not 0 < args.steps <= 6250
            or not 1 <= args.threads <= 8 or not 2 <= args.batch_size <= 64
            or min(args.save_every, args.evaluate_every) < 1 or not 0 < args.lr <= .01
            or args.stage == "matched" and args.steps != 1000
            or args.stage == "full" and {"D50": 3125, "D100": 6250}.get(args.pool) != args.steps
            or args.stage in ("optimization", "throughput", "overfit") and args.steps > 100):
        parser.error("Invalid or unbounded run settings")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
