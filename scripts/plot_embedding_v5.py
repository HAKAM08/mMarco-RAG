"""Plot the recorded pilot and fixed-budget snapshots without reading data."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def point(name, step):
        path = args.directory / f"{name}-{step}-budget_completed.json"
        return json.loads(path.read_text(encoding="utf-8"))["progress"]["history"]

    a, b = (point(f"matched-{arm}", 500) for arm in "ab")
    observed = [("A · historical", "#2754a7", point("pilot-a", 24) + a[1:]),
                ("B · duplicate weighting", "#a84b25", point("pilot-b", 24) + b[1:])]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    metrics = (
        ("Recall@5", "Historical 300-query validation", lambda entry: entry["validation"]["retrieval"]["Recall@5"]),
        ("MRR@10", "Historical 300-query validation", lambda entry: entry["validation"]["retrieval"]["MRR@10"]),
        ("Loss", "Common historical objective on validation", lambda entry: entry["validation"]["historical_validation_loss"]),
        ("Loss", "Cumulative training mean (arm objectives differ)", lambda entry: entry.get("train_loss")),
    )
    for axis, (metric, title, select) in zip(axes.flat, metrics, strict=True):
        for name, color, observations in observed:
            values = [(entry["step"], select(entry)) for entry in observations if select(entry) is not None]
            axis.plot([step for step, _ in values], [value for _, value in values],
                      marker="o", color=color, label=name)
        axis.set(xlabel="Optimizer updates", ylabel=metric, title=title)
        axis.legend()
        axis.grid(alpha=.25)
    with (args.directory / "learning-snapshots.png").open("xb") as file:
        figure.savefig(file, format="png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(12, 4), layout="constrained")
    for axis, label, values in zip(axes, ("V3 Control", "V5-A", "V5-B"), (a[0], a[-1], b[-1]), strict=True):
        cosines = values["validation"]["validation_cosines"]
        bins = [i / 25 for i in range(-25, 26)]
        axis.hist(cosines["positive"], bins=bins, alpha=.55, label="Annotated positive", color="#2754a7")
        axis.hist(cosines["negative"], bins=bins, alpha=.55, label="Annotated negative", color="#a84b25")
        axis.set(title=label, xlabel="Cosine similarity")
        axis.legend(fontsize=8)
    axes[0].set(ylabel="Number of validation triplets")
    with (args.directory / "validation-cosines.png").open("xb") as file:
        figure.savefig(file, format="png", dpi=160)


if __name__ == "__main__":
    main()
