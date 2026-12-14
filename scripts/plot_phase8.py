"""Plot ranked quality and the warm latency trade-off from Phase 8 results."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.switch_backend("Agg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("reports/phase8"))
    args = parser.parse_args()
    development = json.loads((args.directory / "development.json").read_text(encoding="utf-8"))["ranked"]
    synthetic = json.loads((args.directory / "synthetic.json").read_text(encoding="utf-8"))["ranked"]
    series = [
        ("L0", "BM25 L0"), ("L1", "BM25 L1"), ("L0+v7-bigru:0.95", "Fixed BiGRU"),
        ("L0+v7-compact:0.95", "Fixed compact"), ("adaptive:v7-bigru", "Adaptive BiGRU"),
        ("adaptive:v7-compact", "Adaptive compact"), ("all_branches", "All branches"),
        ("L1+v7-compact:0.85", "L1 + compact (.85)"),
    ]
    colors = ["#555d73", "#586da1", "#328b91", "#297d72", "#bd7338", "#8a542c", "#705da0", "#a33e62"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, dataset, metric, title in (
        (axes[0], development, "Recall@5", "Frozen replacement development"),
        (axes[1], synthetic, "evidence_group_recall@5", "Synthetic documents"),
    ):
        for (key, label), color in zip(series, colors, strict=True):
            point = dataset[key]
            ax.scatter(point["p95_ms"], 100 * point[metric], label=label, color=color, s=55)
        ax.set_title(title)
        ax.set_xlabel("Warm p95 retrieval (ms)")
        ax.set_ylabel(metric.replace("evidence_group_recall", "Evidence-group recall") + " (%)")
        ax.grid(alpha=.25)
    axes[1].legend(loc="lower right", fontsize=8)
    figure.savefig(args.directory / "ranked-tradeoff.png", dpi=170)


if __name__ == "__main__":
    main()
