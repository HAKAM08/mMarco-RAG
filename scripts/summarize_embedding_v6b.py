"""Aggregate completed matched Phase 6B seeds on their shared development queries."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.acquire_mmarco_v5c import publish_json
from scripts.v5b_common import delta_summary


MODELS = ("bigru endpoint", "transformer endpoint")


def aggregate(evaluations, *, full=False, models=MODELS,
              pair="endpoint_Transformer_minus_BiGRU"):
    ordered_queries = None
    settings = None
    results = []
    deltas = []
    for evaluation in evaluations:
        config = evaluation["configuration"]
        common = {key: value for key, value in config.items() if key not in
                  ("init_seed", "order_seed", "dropout_seed")}
        if settings is None:
            settings = common
        stage, steps = ("full", 6250) if full else ("matched", 1000)
        if common != settings or common["stage"] != stage or common["steps"] != steps:
            raise ValueError("Expected an identical dataset and compatible training settings")
        if full and not evaluation["ordered_exposure"]["full_pool_covered"]:
            raise ValueError("Incomplete D100 exposure")
        seed = config["init_seed"]
        if any(result["seed"] == seed for result in results):
            raise ValueError("Repeated initialization seed")
        primary = evaluation["primary"]["results"]["replacement_development"]
        rows = primary["matched_scaling"][pair]["paired"][0]["query_rows"]
        queries = [(row["query_sha256"], row["gold_ids"]) for row in rows]
        if ordered_queries is None:
            ordered_queries = queries
        if queries != ordered_queries:
            raise ValueError("The ordered queries or relevance judgments differ across seeds")
        per_query = []
        for row in rows:
            gold = set(row["gold_ids"])
            per_query.append((len(gold.intersection(row["candidate"][:5]))
                              - len(gold.intersection(row["control"][:5]))) / len(gold))
        deltas.append(per_query)
        comparison_key = "paired_recall5" if full else "transformer_minus_bigru_recall5"
        results.append({"seed": seed, "order_seed": config["order_seed"], "dropout_seed": config["dropout_seed"],
                        "metrics": {model: primary["metrics"][model] for model in models},
                        comparison_key: delta_summary(per_query)})
    if len(results) < 2:
        raise ValueError("At least two matched seeds are required")
    summary = {}
    for model in models:
        summary[model] = {}
        for metric in results[0]["metrics"][model]:
            values = [result["metrics"][model][metric] for result in results]
            summary[model][metric] = {"mean": mean(values), "seed_sample_sd": stdev(values)}
    return {"settings": settings, "seeds": results, "metrics_across_seeds": summary,
            comparison_key: {
                "fixed_seeds_paired_query_bootstrap": delta_summary(np.mean(deltas, axis=0)),
                "seed_delta_sample_sd": stdev(mean(seed_delta) for seed_delta in deltas),
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--full", action="store_true", help="Aggregate full D100 comparison")
    parser.add_argument("--compact", action="store_true", help="Include compact comparisons with both controls")
    args = parser.parse_args()
    if args.compact and not args.full:
        parser.error("--compact requires --full")
    evaluations = [json.loads(path.read_text(encoding="utf-8")) for path in args.evaluations]
    result = aggregate(evaluations, full=args.full)
    compact = "transformer-compact endpoint"
    if args.compact:
        result["compact_minus_bigru"] = aggregate(
            evaluations, full=True, models=(MODELS[0], compact), pair="endpoint_Compact_minus_BiGRU")
        result["compact_minus_transformer"] = aggregate(
            evaluations, full=True, models=(MODELS[1], compact), pair="endpoint_Compact_minus_Transformer")
    publish_json(args.output, result)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        for seed in result["seeds"]:
            scores = seed["metrics"].copy()
            labels = ["BiGRU", "Transformer"]
            models = list(MODELS)
            if args.compact:
                compact_seed = next(item for item in result["compact_minus_bigru"]["seeds"]
                                    if item["seed"] == seed["seed"])
                scores.update(compact_seed["metrics"])
                labels.append("Compact Transformer")
                models.append(compact)
            axis.plot(labels, [100 * scores[model]["Recall@5"] for model in models],
                      marker="o", label=f"Initialization seed {seed['seed']}")
        axis.set(ylabel="Development Recall@5 (%)",
                 title="Full D100 endpoints" if args.full else "Matched 1,000-update endpoints")
        axis.legend()
        axis.grid(axis="y", alpha=.25)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        with args.plot.open("xb") as output:
            figure.savefig(output, format="png", dpi=200)
        plt.close(figure)


if __name__ == "__main__":
    main()
