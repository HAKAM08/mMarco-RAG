"""Render measured Phase 7 continuation learning and retrieval comparisons."""
import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.teacher_cache_v7 import REPORTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("bigru", "transformer-compact"), default="bigru")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", args.tag):
        parser.error("Invalid tag")
    suffix = "-" + args.tag if args.tag else ""
    evaluation = json.loads(args.evaluation.read_text())
    group = evaluation["primary"]["results"]["replacement_development"]
    metrics = group["metrics"]
    out = REPORTS / "plots" / (args.architecture + suffix)
    out.mkdir(parents=True, exist_ok=True)
    if args.diagnostics_only:
        descriptors = evaluation["primary"]["descriptors"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        seed_labels = [str(seed) for seed in args.seeds]
        for arm, label, marker in (("control", "Supervised", "o"), ("kd", "Distilled", "s")):
            counts = [evaluation["transfer"][seed][f"teacher_only_recovered_by_{arm}"] for seed in seed_labels]
            axes[0].plot(seed_labels, counts, marker=marker, label=label)
        names = ["Teacher", f"Original {args.architecture} {args.seeds[0]}", f"kd {args.seeds[0]}"]
        labels = ["Teacher", "Original", "Distilled"]
        axes[1].bar(labels, [descriptors[name]["parameters"]/1e6 for name in names])
        axes[2].bar(labels, [descriptors[name]["checkpoint_bytes"]/2**20 for name in names])
        axes[0].set(xlabel="Seed", ylabel="Teacher-only hits recovered")
        axes[0].legend()
        axes[1].set(ylabel="Trainable parameters (millions)")
        axes[2].set(ylabel="Research checkpoint (MiB)")
        for axis in axes:
            axis.grid(axis="y", alpha=.2)
        with (out / "transfer-and-storage.png").open("xb") as stream:
            fig.savefig(stream, format="png", dpi=185)
        plt.close(fig)
        return
    for seed in args.seeds:
        fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout="constrained")
        for arm, label in (("control", "Supervised"), ("kd", "Distilled")):
            ledger = REPORTS / f"{args.architecture}-s{seed}-{arm}{suffix}-6250-budget_completed.json"
            p = json.loads(ledger.read_text())["progress"]
            history = p["history"]
            for axis, key, title in ((axes[0,0], "supervised_loss", "Supervised contrastive loss"),
                                     (axes[0,1], "scaled_kd_loss", "Temperature-scaled KL"),
                                     (axes[0,2], "top1_agreement", "Teacher top-1 agreement")):
                block = [history[i:i+125] for i in range(0,len(history),125)]
                axis.plot([b[-1]["step"] for b in block], [sum(v[key] for v in b)/len(b) for b in block],
                          label=label)
                axis.set(title=title, xlabel="Updates")
            points = p["evaluations"]
            for axis, metric, x, units in ((axes[1,0], "Recall@5", "step", "Updates"),
                                           (axes[1,1], "Recall@5", "wall_seconds", "Seconds"),
                                           (axes[1,2], "MRR@10", "step", "Updates"),
                                           (axes[2,0], "nDCG@10", "step", "Updates")):
                axis.plot([v[x] for v in points], [v["validation"]["retrieval"][metric] for v in points],
                          label=label)
                if arm == "control":
                    axis.axhline(metrics["Teacher"][metric], ls="--", color="gray", label="Fixed teacher")
                    axis.axhline(metrics[f"Original {args.architecture} {seed}"][metric], ls=":", color="black",
                                 label="Original student")
                axis.set(title=metric, xlabel=units)
            vals = points[-1]["validation"]["validation_cosines"]
            for axis, key in ((axes[2,1], "positive"), (axes[2,2], "negative")):
                axis.hist(vals[key], bins=[i/25 for i in range(-25,26)], histtype="step", label=label)
                axis.set(title=f"{key.title()} cosine", xlabel="Cosine")
        for axis in axes.flat:
            axis.legend(fontsize=7)
            axis.grid(alpha=.2)
        with (out / f"seed-{seed}-learning.png").open("xb") as stream:
            fig.savefig(stream, format="png", dpi=185)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for seed in args.seeds:
        names = [f"Original {args.architecture} {seed}", f"control {seed}", f"kd {seed}"]
        axes[0].plot(["Original", "Control", "KD"], [metrics[n]["Recall@5"] for n in names], marker="o",
                     label=f"Seed {seed}")
        for name in names:
            axes[1].plot([5,10,20,50], [group["complementarity"][name][str(k)]["unique_dense_gold"]
                                        for k in (5,10,20,50)], marker=".", label=name)
        axes[2].scatter([evaluation["primary"]["descriptors"][n]["passages_per_second"] for n in names],
                        [metrics[n]["Recall@5"] for n in names], label=f"Seed {seed}")
    axes[0].axhline(metrics["Teacher"]["Recall@5"], ls="--", color="gray", label="Teacher")
    axes[0].set(ylabel="Development Recall@5")
    axes[1].set(xlabel="Candidate depth", ylabel="Gold pairs exclusive to dense")
    axes[2].set(xlabel="Passages/s", ylabel="Development Recall@5")
    for axis in axes:
        axis.legend(fontsize=7)
        axis.grid(alpha=.2)
    with (out / "comparison.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    main()
