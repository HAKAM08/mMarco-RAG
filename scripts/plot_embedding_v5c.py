"""Plot measured fixed-compute curves and validation cosine distributions."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reports = {run: json.loads((args.directory / f"{run}-100-budget_completed.json").read_text())
               for run in args.runs}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, axis in zip(("step", "examples"), axes):
        for run, report in reports.items():
            curve = report["progress"]["history"]
            axis.plot([point[key] for point in curve], [point["cumulative_loss_mean"] for point in curve],
                      marker=".", label=run)
        axis.set(xlabel="Optimizer updates" if key == "step" else "Consumed examples",
                 ylabel="Cumulative training loss", title="Matched fixed-compute continuation")
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    with (args.directory / "fixed-compute-curves.png").open("xb") as file:
        figure.savefig(file, dpi=150, format="png")
    plt.close(figure)
    count = len(reports)
    figure, axes = plt.subplots(2, (count + 1) // 2, figsize=(12, 6), squeeze=False, sharex=True, sharey=True,
                               layout="constrained")
    for axis, (run, report) in zip(axes.flat, reports.items()):
        cosines = report["progress"]["validation"]["validation_cosines"]
        bins = [i / 25 for i in range(-25, 26)]
        axis.hist(cosines["positive"], bins=bins, alpha=.55, label="Annotated positive")
        axis.hist(cosines["negative"], bins=bins, alpha=.55, label="Annotated negative")
        axis.set(title=run, xlabel="Cosine")
        axis.legend(fontsize=7)
    with (args.directory / "expansion-development-cosines.png").open("xb") as file:
        figure.savefig(file, dpi=150, format="png")


if __name__ == "__main__":
    main()
