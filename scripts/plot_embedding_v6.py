"""Render loss, development, similarity and throughput comparisons."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bigru", type=Path, required=True, help="BiGRU run ledger JSON")
    parser.add_argument("--transformer", type=Path, required=True, help="Transformer run ledger JSON")
    parser.add_argument("--compact", type=Path, help="Optional compact Transformer run ledger JSON")
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(exist_ok=True, parents=True)
    inputs = {"BiGRU": args.bigru, "Transformer": args.transformer}
    if args.compact:
        inputs["Transformer-Compact"] = args.compact
    ledgers = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in inputs.items()}
    data = {name: ledger["progress"] for name, ledger in ledgers.items()}
    timed = all("wall_seconds" in point for run in data.values() for point in run["evaluations"])
    time_key = "wall_seconds" if timed else "seconds"
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for name, progress in data.items():
        curve, evaluation = progress["history"], progress["evaluations"]
        rate = [point["validation"]["retrieval"]["Recall@5"] for point in evaluation]
        axes[0, 0].plot([point["step"] for point in curve], [point["loss"] for point in curve], alpha=.8, label=name)
        axes[0, 1].plot([point["step"] for point in evaluation], rate, marker="o", label=name)
        axes[1, 0].plot([point[time_key] for point in evaluation],
                        rate, marker="o", label=name)
        axes[1, 1].plot([point["step"] for point in evaluation],
                        [point["validation"]["cosine_margin"] for point in evaluation], marker="o", label=name)
    for axis, x, y in zip(axes.flat, ("Updates", "Updates", "Wall seconds" if timed else "Update wall seconds", "Updates"),
                          ("Training loss", "Development Recall@5", "Development Recall@5", "Cosine margin")):
        axis.set(xlabel=x, ylabel=y)
        axis.legend()
        axis.grid(alpha=.25)
    if all(point["examples"] == point["unique_examples"] == 16 * point["step"]
           for run in data.values() for point in run["evaluations"]):
        axes[0, 1].secondary_xaxis("top", functions=(lambda steps: steps * 16, lambda rows: rows / 16)
                                 ).set_xlabel("Distinct training rows")
    with (args.output_dir / "learning-curves.png").open("xb") as out:
        figure.savefig(out, dpi=150, format="png")
    plt.close(figure)
    figure, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 4),
                                layout="constrained", sharex=True, sharey=True)
    for axis, (name, progress) in zip(axes, data.items()):
        samples = progress["evaluations"][-1]["validation"]["validation_cosines"]
        bins = [i / 25 for i in range(-25, 26)]
        axis.hist(samples["positive"], bins=bins, alpha=.5, label="Positive")
        axis.hist(samples["negative"], bins=bins, alpha=.5, label="Explicit negative")
        axis.set(title=name, xlabel="Cosine similarity", ylabel="Triplets")
        axis.legend()
    with (args.output_dir / "cosine-distributions.png").open("xb") as out:
        figure.savefig(out, dpi=150, format="png")
    plt.close(figure)
    primary = json.loads(args.evaluation.read_text(encoding="utf-8"))["primary"]
    timings = primary["descriptors"]
    figure, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    axes[0].bar(list(data), [run["examples"]/run["seconds"] for run in data.values()])
    axes[1].bar(list(data), [timings[name.lower() + " endpoint"]["passages_per_second"] for name in data])
    axes[2].bar(list(data), [timings[name.lower() + " endpoint"]["query_encode_including_tokenization"]["median_ms"]
                            for name in data])
    for axis, label in zip(axes, ("Training examples/s", "Passages encoded/s", "Median query ms")):
        axis.set_ylabel(label)
    with (args.output_dir / "throughput.png").open("xb") as out:
        figure.savefig(out, dpi=150, format="png")
    plt.close(figure)

    metrics = primary["results"]["replacement_development"]["metrics"]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for name, progress in data.items():
        evaluations = progress["evaluations"]
        steps = [point["step"] for point in evaluations]
        axes[0, 0].plot(steps, [point["validation"]["retrieval"]["MRR@10"] for point in evaluations],
                        marker="o", label=name)
        axes[0, 1].plot(steps, [point["validation"]["effective_query_rank"] for point in evaluations],
                        marker="o", label=name)
    for axis, label in zip(axes[0], ("Development MRR@10", "Effective query rank")):
        axis.set(xlabel="Updates", ylabel=label)
        axis.legend()
        axis.grid(alpha=.25)
    memory = {name: ledger["memory"]["bytes"] / 2**20 for name, ledger in ledgers.items() if ledger["memory"]}
    if memory:
        axes[1, 0].bar(list(memory), list(memory.values()))
    axes[1, 0].set_ylabel("Training process peak memory (MiB)")
    groups = tuple(name.lower() + " endpoint" for name in data) + ("V3 Control", "BM25 L0", "BM25 L1")
    for index, metric in enumerate(("Recall@5", "MRR@10", "nDCG@10")):
        axes[1, 1].barh([i + index * .23 for i in range(len(groups))],
                        [metrics[name][metric] for name in groups], height=.22, label=metric)
    axes[1, 1].set_yticks([i + .23 for i in range(len(groups))], groups)
    axes[1, 1].set(xlim=(0, 1), title="Replacement development endpoints")
    axes[1, 1].legend(loc="lower right")
    with (args.output_dir / "ranking-and-resource-diagnostics.png").open("xb") as out:
        figure.savefig(out, dpi=200, format="png")
    plt.close(figure)

    if args.compact:
        figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for name, progress in data.items():
            evaluations = progress["evaluations"]
            axis.plot([point["step"] for point in evaluations],
                      [point["validation"]["retrieval"]["nDCG@10"] for point in evaluations],
                      label=name)
        axis.set(xlabel="Updates", ylabel="Development nDCG@10")
        axis.legend()
        axis.grid(alpha=.25)
        with (args.output_dir / "ndcg-learning-curve.png").open("xb") as out:
            figure.savefig(out, dpi=200, format="png")
        plt.close(figure)

    import numpy as np
    from scripts.benchmark_retrieval_phase1a import ROOT
    from scripts.evaluate_embedding_v5 import study_fixture
    from scripts.v5_common import Tokens, embed
    from scripts.v6_common import load_v6

    rows, _, _ = study_fixture()
    documents = sorted({row["document_id"] for row in rows})
    figure, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 4), layout="constrained")
    tokens = Tokens(192)
    for axis, name in zip(axes, data):
        model, _ = load_v6(ROOT / timings[name.lower() + " endpoint"]["checkpoint"])
        vectors = embed(model, tokens, [row["text"] for row in rows])
        centered = vectors - vectors.mean(axis=0)
        _, _, axes_pca = np.linalg.svd(centered, full_matrices=False)
        xy = centered @ axes_pca[:2].T
        for document in documents:
            positions = [i for i, row in enumerate(rows) if row["document_id"] == document]
            axis.scatter(*xy[positions].T, label=document, s=22)
        axis.set(title=name, xlabel="PC1 (independent fit)", ylabel="PC2")
    axes[-1].legend(fontsize=6, loc="best")
    figure.suptitle("Same 24 synthetic passages")
    with (args.output_dir / "paired-synthetic-pca.png").open("xb") as out:
        figure.savefig(out, dpi=150, format="png")


if __name__ == "__main__":
    main()
