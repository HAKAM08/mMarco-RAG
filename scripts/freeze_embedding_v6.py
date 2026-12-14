"""Choose a common optimizer from equal training-only pilots and freeze the comparison."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.acquire_mmarco_v5c import publish_json
from scripts.benchmark_retrieval_phase1a import ROOT

REPORTS = ROOT / "reports/phase6"


def read(run, steps):
    return json.loads((REPORTS / f"{run}-{steps}-budget_completed.json").read_text(encoding="utf-8"))


def choose():
    scores = {}
    for rate, code in ((.0001, "1"), (.0003, "3"), (.001, "10")):
        rows = {}
        for architecture in ("bigru", "transformer"):
            run = read(f"opt-{architecture}-{code}", 12)
            p = run["progress"]
            start, end = (p[f"training_fixture_{name}"]["loss"] for name in ("initial", "final"))
            rows[architecture] = {"initial_loss": start, "final_loss": end, "relative_drop": (start-end)/start,
                                  "all_gradient_norms_positive": all(x["grad"] > 0 for x in p["history"])}
        scores[str(rate)] = rows
    valid = {rate: mean(row["relative_drop"] for row in runs.values()) for rate, runs in scores.items()
             if all(row["relative_drop"] > 0 and row["all_gradient_norms_positive"] for row in runs.values())}
    if not valid:
        raise ValueError("Neither common optimization configuration passed the sanity gate")
    lr = float(max(valid, key=valid.get))
    publish_json(REPORTS / "selected-optimizer.json", {"learning_rate": lr, "rates": scores,
                                                        "selection": "training-only mean relative objective drop"})


def freeze():
    selected = json.loads((REPORTS / "selected-optimizer.json").read_text())
    lr = selected["learning_rate"]
    estimates, checks = {}, {}
    for architecture in ("bigru", "transformer"):
        pilot = read(f"pilot-{architecture}", 16)
        overfit = read(f"overfit-{architecture}", 24)
        if pilot["config"]["lr"] != lr or overfit["config"]["lr"] != lr:
            raise ValueError("Pilot optimizer does not match the comparison")
        p, o = pilot["progress"], overfit["progress"]
        before, after = (o[f"training_fixture_{name}"] for name in ("initial", "final"))
        margin = lambda point: point["positive_cosine"]-point["negative_cosine"]
        if not (after["loss"] < before["loss"] and margin(after) > margin(before)
                and after["recall_at_5"] > before["recall_at_5"] and
                overfit["identity"]["initial_weights"] != o["final_weight_sha256"]
                and all(x["grad"] > 0 for x in o["history"])):
            raise ValueError(f"Overfit sanity gate failed for {architecture}")
        checks[architecture] = {"before": before, "after": after}
        per_step = p["seconds"]/p["step"]
        eval_s = mean(item["validation_seconds"] for item in p["evaluations"])
        estimates[architecture] = {"seconds_per_update": per_step, "evaluation_seconds": eval_s,
                                   "1000_updates_seconds": 1000*per_step,
                                   "1000_including_validation_seconds": 1000*per_step + 5*eval_s,
                                   "D50_epoch_update_seconds": 3125*per_step,
                                   "D100_epoch_update_seconds": 6250*per_step}
    pair_s = sum(x["1000_including_validation_seconds"] for x in estimates.values())
    publish_json(REPORTS / "training-plan.json", {
        "status": "frozen_before_matched_training", "dataset": "frozen-pools", "main_pool": "D100",
        "learning_rate": lr, "threads": 2, "batch_size": 16, "dropout": .2, "sequence_cap": 192,
        "init_seed": 44, "order_seed": 4242, "dropout_seed": 1044, "scheduler": None,
        "weight_decay": .01, "temperature": .1, "gradient_clip": 1., "optimizer": "AdamW",
        "matched_updates": 1000, "validate_at": [0, 250, 500, 750, 1000], "primary": "replacement development",
        "comparative_scope": "random initialization, equal updates, different parameter counts",
        "overfit": checks, "measured_projections": estimates, "bounded_pair_window_seconds": 900,
        "run_matched_pair_now": pair_s <= 900, "pair_seconds_including_validation": pair_s,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("choose", "freeze"))
    if parser.parse_args().action == "choose":
        choose()
    else:
        freeze()
