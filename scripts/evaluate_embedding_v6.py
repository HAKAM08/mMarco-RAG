"""Evaluate an explicitly matched architecture pair on frozen development data."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

import torch

from scripts.acquire_mmarco_v5c import publish_json, sha, workdir
from scripts.benchmark_retrieval_phase1a import DEFAULT, ROOT, VALIDATION, environment, peak_process_memory, validation_fixture
from scripts.evaluate_embedding_v5 import study_fixture
from scripts.evaluate_embedding_v5b import encode_run
from scripts.evaluate_embedding_v5c import evaluate_group
from scripts.train_embedding_v5c import checked_paths
from scripts.v5_common import batch_order, read_split
from scripts.v6_common import load_v6
from scripts.verify_mmarco_v5c import records


def encode_model(path, *args):
    if path.is_relative_to(ROOT / "checkpoints/v6"):
        return encode_run(path, *args, loader=load_v6, verified_manifest=True)
    return encode_run(path, *args)


def verify_ordered_exposure(config, pool_size, checkpoints):
    """Check saved coverage against the deterministic batch schedule for every arm."""
    batch_size = config["batch_size"]
    batches_per_epoch = (pool_size + batch_size - 1) // batch_size
    expected = bytearray(pool_size)
    ordered_hash = sha256()
    examples = 0
    for start_step in range(0, config["steps"], batches_per_epoch):
        order = batch_order(pool_size, config["order_seed"], start_step // batches_per_epoch)
        rows = order[:min(config["steps"] - start_step, batches_per_epoch) * batch_size]
        examples += len(rows)
        for row in rows:
            expected[row] = 1
            ordered_hash.update(row.to_bytes(8, "little"))
    for checkpoint in checkpoints.values():
        if checkpoint["consumed"] != expected or checkpoint["progress"]["examples"] != examples:
            raise ValueError("Saved row exposure disagrees with the deterministic batch schedule")
    return {"ordered_row_ids_sha256": ordered_hash.hexdigest(), "encoding": "uint64 little-endian",
            "exposures": examples, "unique_rows": sum(expected), "full_pool_covered": all(expected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="frozen-pools")
    parser.add_argument("--runs", nargs=2, required=True, metavar=("BIGRU", "TRANSFORMER"))
    parser.add_argument("--compact-run", help="Optional matched compact Transformer run")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--continuity", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model_paths = {"V3 Control": DEFAULT, "V3 Mined": ROOT / "checkpoints/v3/mined_best.pt",
                   "V5-A": ROOT / "checkpoints/v5/matched-a/best.pt", "V5-B": ROOT / "checkpoints/v5/matched-b/best.pt",
                   "best V5B": ROOT / "checkpoints/v5b/seed46-l192/endpoint.pt",
                   "best V5C": ROOT / "checkpoints/v5c/seed45-D100/endpoint.pt"}
    training_configs, endpoints, coverage, checkpoint_inventory = {}, {}, {}, {}
    runs = dict(zip(("bigru", "transformer"), args.runs, strict=True))
    if args.compact_run:
        runs["transformer-compact"] = args.compact_run
    for architecture, name in runs.items():
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", name):
            parser.error("Invalid run name")
        for stage, filename in (("initial", "initial.pt"), ("endpoint", "endpoint.pt")):
            path = ROOT / "checkpoints/v6" / name / filename
            if path.resolve() != path:
                raise ValueError("Unexpected checkpoint location")
            _, checkpoint = load_v6(path)
            if checkpoint["architecture"] != architecture:
                raise ValueError("Checkpoint architecture does not match its comparison arm")
            model_paths[architecture + " " + stage] = path
            if stage == "endpoint":
                config = checkpoint["config"]
                training_configs[architecture] = {key: val for key, val in config.items() if key != "architecture"}
                endpoints[architecture] = checkpoint
    config = training_configs["bigru"]
    if any(config != other for other in training_configs.values()) or config["dataset"] != args.dataset:
        raise ValueError("Training configuration is not matched")
    train, dev, manifest = checked_paths(workdir(args.dataset), config["pool"])
    for name, checkpoint in endpoints.items():
        progress, identity = checkpoint["progress"], checkpoint["identity"]
        if (progress["step"] != config["steps"] or identity["dataset"] != sha(train)
                or identity["development"] != sha(dev) or sum(checkpoint["consumed"]) != progress["unique_examples"]):
            raise ValueError("Endpoint data identity or completion mismatch")
        coverage[name] = {"updates": progress["step"], "examples": progress["examples"],
                          "unique": progress["unique_examples"], "pool_size": manifest["datasets"][config["pool"]]["rows"]}
        run_dir = model_paths[name + " endpoint"].parent
        inventory = {}
        for filename in ("initial.pt", "resume.pt", "best.pt", "endpoint.pt"):
            path = run_dir / filename
            _, saved = load_v6(path)
            if saved["identity"] != identity or saved["config"] != checkpoint["config"]:
                raise ValueError("Checkpoint identity differs within the run")
            saved_progress = saved["progress"]
            entry = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path),
                     "step": saved_progress["step"], "embedding": saved["embedding"]}
            if saved_progress["evaluations"] and filename in ("best.pt", "endpoint.pt"):
                entry["scheduled_retrieval"] = saved_progress["evaluations"][-1]["validation"]["retrieval"]
            inventory[filename] = entry
        checkpoint_inventory[name] = inventory
    if any(endpoints["bigru"]["consumed"] != arm["consumed"] for arm in endpoints.values()):
        raise ValueError("Paired experiments used different training rows")
    ordered_exposure = None
    if config["stage"] in ("matched", "full", "throughput"):
        ordered_exposure = verify_ordered_exposure(config, coverage["bigru"]["pool_size"], endpoints)
    pairs = {"endpoint_Transformer_minus_BiGRU": [("bigru endpoint", "transformer endpoint")],
             "BiGRU_training": [("bigru initial", "bigru endpoint")],
             "Transformer_training": [("transformer initial", "transformer endpoint")]}
    if args.compact_run:
        pairs.update({
            "endpoint_Compact_minus_BiGRU": [("bigru endpoint", "transformer-compact endpoint")],
            "endpoint_Compact_minus_Transformer": [("transformer endpoint", "transformer-compact endpoint")],
            "Compact_training": [("transformer-compact initial", "transformer-compact endpoint")],
        })
    phase_start = perf_counter()
    primary = evaluate_group(model_paths, list(records(dev)), {"replacement_development": lambda _: True},
                             study_fixture(), pairs, encoder=encode_model)
    result = {"configuration": config, "coverage": coverage, "ordered_exposure": ordered_exposure,
              "cpu_loaded_checkpoints": checkpoint_inventory,
              "comparison_scope": "engineering pilot" if config["steps"] < 1000 else "matched scratch training",
              "primary": primary, "timing_seconds": {"primary": perf_counter() - phase_start},
              "original_heldout_exclusion": "unverified", "software": environment()}
    if args.continuity:
        phase_start = perf_counter()
        historical = read_split(VALIDATION)
        sample = set(validation_fixture(historical, 42, 300)[0])
        result["continuity_only"] = evaluate_group(model_paths, historical, {
            "historical_300": lambda query: query in sample,
            "supplementary_1654": lambda query: query not in sample,
        }, reference_pool_pairs=pairs, encoder=encode_model)
        result["timing_seconds"]["continuity"] = perf_counter() - phase_start
    result["memory"] = peak_process_memory()
    publish_json(args.output, result)


if __name__ == "__main__":
    main()
