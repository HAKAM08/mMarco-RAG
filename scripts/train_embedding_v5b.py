"""Run the frozen Phase 5B mean-pooling arms using the Phase 5A trainer."""
import argparse
import json
from pathlib import Path
import re

from scripts.train_embedding_v5 import run
from scripts.v5b_common import ROOT, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--cap", required=True, type=int, choices=(192, 256))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inference-report", type=Path, default=ROOT / "reports/phase5b/inference.json")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]{1,50}", args.run_id):
        parser.error("Run ID must be a simple name")
    if not args.inference_report.is_file():
        parser.error("Complete the inference-only comparison first")
    inference = json.loads(args.inference_report.read_text(encoding="utf-8"))
    if (inference.get("status"), inference.get("stage")) != ("complete", "inference"):
        parser.error("The input must be a completed inference-only comparison")
    if (ROOT / "checkpoints/v5b" / args.run_id / "endpoint.pt").exists():
        parser.error("Fixed endpoint already exists")
    settings = protocol()["training"]
    if args.seed not in settings["seeds"]:
        parser.error("Seed is outside the frozen protocol")
    args.research_phase, args.sequence_cap, args.arm = "v5b", args.cap, "A"
    args.epochs, args.patience, args.save_every = 1, 2, 25
    args.max_steps = settings["pilot_updates" if args.pilot else "fixed_updates"]
    for key in ("threads", "batch_size", "temperature", "learning_rate"):
        setattr(args, key, settings[key])
    run(args)


if __name__ == "__main__":
    main()
