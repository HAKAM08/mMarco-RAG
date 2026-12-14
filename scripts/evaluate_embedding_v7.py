"""Score completed Phase 7 continuation pairs without the teacher cache."""
import argparse
from pathlib import Path
import re
from statistics import mean, stdev

import torch

from scripts.acquire_mmarco_v5c import publish_json, sha, workdir
from scripts.benchmark_retrieval_phase1a import DEFAULT, ROOT, VALIDATION, peak_process_memory, validation_fixture
from scripts.evaluate_embedding_v5 import study_fixture
from scripts.evaluate_embedding_v5b import encode_run
from scripts.evaluate_embedding_v5c import evaluate_group
from scripts.evaluate_embedding_v6 import encode_model, verify_ordered_exposure
from scripts.teacher_cache_v7 import TEACHER, TEACHER_SHA
from scripts.train_embedding_v5c import checked_paths
from scripts.train_embedding_v7 import initial_path
from scripts.v5_common import read_split
from scripts.v6_common import load_v6
from scripts.verify_mmarco_v5c import records


def encode(path, *args):
    if path.is_relative_to(ROOT / "checkpoints/v7"):
        return encode_run(path, *args, loader=lambda p: load_v6(p, initialization="continuation"),
                          verified_manifest=True)
    return encode_model(path, *args)


def review_cases(primary, fixture, seeds):
    passages, questions, _ = fixture
    descriptors = primary["descriptors"]
    result = []
    for seed in seeds:
        names = ("Teacher", f"control {seed}", f"kd {seed}")
        by_model = {name: {row["question_id"]: row for row in descriptors[name]["synthetic"]["cases"]}
                    for name in names}
        candidates = []
        for question in questions:
            qid = question["question_id"]
            contrasts = {name: by_model[name][qid]["coverage"][5] for name in names}
            if None in contrasts.values() or len(set(contrasts.values())) == 1:
                continue
            candidates.append({"seed": seed, "question_id": qid, "question": question["question"],
                               "expected_evidence": question["evidence"], "coverage_at_5": contrasts,
                               "retrieved": {name: [{"rank": rank, "passage": passages[index],
                                                     "human_relevance": None}
                                                    for rank, index in enumerate(by_model[name][qid]["ranks"][:5], 1)]
                                             for name in names}, "human_review": "pending"})
        result.extend(candidates[:6])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("bigru", "transformer-compact"), default="bigru")
    parser.add_argument("--seeds", nargs="+", type=int, choices=(44,45), default=[44,45])
    parser.add_argument("--continuity", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", default="", help="Use the same tag as the reproduced training runs")
    parser.add_argument("--inference-arm", choices=("control", "kd"),
                        help="Benchmark one completed student in isolation without loading a teacher")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Repeated evaluation seed")
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", args.tag):
        parser.error("Invalid tag")
    suffix = "-" + args.tag if args.tag else ""
    torch.set_num_threads(2)
    train, dev, _ = checked_paths(workdir("frozen-pools"), "D100")
    if args.inference_arm:
        if len(args.seeds) != 1:
            parser.error("Isolated inference requires one seed")
        path = ROOT / "checkpoints/v7" / f"{args.architecture}-s{args.seeds[0]}-{args.inference_arm}{suffix}" / "endpoint.pt"
        rows = list(records(dev))
        queries, corpus, ids, _, _ = validation_fixture(rows, 42, 0)
        sample, *_ = validation_fixture(rows, 42, 300)
        _, measurements = encode(path, 192, queries, corpus, ids, sample, None)
        model, _ = load_v6(path, initialization="continuation")
        measurements["peak_process_memory"] = peak_process_memory()
        measurements["weights_bytes"] = sum(p.numel()*p.element_size() for p in model.parameters())
        publish_json(args.output, measurements)
        return
    train_sha, dev_sha = sha(train), sha(dev)
    paths = {"Teacher": TEACHER, "V3 Control": DEFAULT,
             **{f"Original {architecture} {seed}": initial_path(architecture, seed)
                for architecture in ("bigru", "transformer-compact") for seed in (44,45)}}
    pairs = {"KD minus control": [], "KD minus original": [], "Control minus original": []}
    exposure, inventory = {}, {}
    for seed in args.seeds:
        endpoints = {}
        original = f"Original {args.architecture} {seed}"
        for arm in ("control", "kd"):
            folder = ROOT / "checkpoints/v7" / f"{args.architecture}-s{seed}-{arm}{suffix}"
            paths[f"{arm} {seed}"] = folder / "endpoint.pt"
            checkpoints = {name: load_v6(folder / name, initialization="continuation")[1]
                           for name in ("initial.pt", "resume.pt", "best.pt", "endpoint.pt")}
            endpoint = checkpoints["endpoint.pt"]
            config, identity = endpoint["config"], endpoint["identity"]
            if (endpoint["architecture"] != args.architecture or config["init_seed"] != seed
                    or config["alpha"] != (.5 if arm == "kd" else 0.)
                    or identity["student_checkpoint"] != sha(paths[original])
                    or identity["teacher"] != TEACHER_SHA or identity["dataset"] != train_sha
                    or identity["development"] != dev_sha or endpoint["progress"]["step"] != 6250
                    or endpoint["progress"]["unique_examples"] != 100000
                    or any(c["identity"] != identity or c["config"] != config for c in checkpoints.values())):
                raise ValueError("Incorrect continuation checkpoint provenance or budget")
            endpoints[arm] = endpoint
            inventory[f"{arm} {seed}"] = {name: {"sha256": sha(folder / name), "step": c["progress"]["step"],
                                                   "embedding": c["embedding"]}
                                           for name, c in checkpoints.items()}
        control, kd = (endpoints[arm] for arm in ("control", "kd"))
        if (control["identity"] != kd["identity"]
                or control["config"] | {"alpha": .5} != kd["config"]):
            raise ValueError("Unmatched continuation pair")
        exposure[seed] = verify_ordered_exposure(control["config"], 100000, endpoints)
        if not exposure[seed]["full_pool_covered"]:
            raise ValueError("Incomplete continuation exposure")
        pairs["KD minus control"].append((f"control {seed}", f"kd {seed}"))
        pairs["KD minus original"].append((original, f"kd {seed}"))
        pairs["Control minus original"].append((original, f"control {seed}"))
    fixture = study_fixture()
    primary = evaluate_group(paths, list(records(dev)), {"replacement_development": lambda _: True},
                             fixture, pairs, encoder=encode)
    results = primary["results"]["replacement_development"]
    scores = results["metrics"]
    teacher = scores["Teacher"]["Recall@5"]
    summary, transfer = {}, {}
    for arm in ("control", "kd"):
        summary[arm] = {metric: {"mean": mean(values), "seed_sd": stdev(values) if len(values)>1 else None}
                        for metric in scores[f"{arm} {args.seeds[0]}"]
                        for values in [[scores[f"{arm} {seed}"][metric] for seed in args.seeds]]}
    for seed in args.seeds:
        original = f"Original {args.architecture} {seed}"
        base = scores[original]["Recall@5"]
        transfer[seed] = {arm: (scores[f"{arm} {seed}"]["Recall@5"]-base)/(teacher-base)
                          for arm in ("control", "kd")}
        rows = [results["versus_V3"][name]["query_rows"]
                for name in ("Teacher", original, f"control {seed}", f"kd {seed}")]
        counts = {"teacher_only_vs_original": 0, "teacher_only_recovered_by_control": 0,
                  "teacher_only_recovered_by_kd": 0, "teacher_miss_control_hit_kd_miss": 0}
        for t, o, c, k in zip(*rows, strict=True):
            gold = set(t["gold_ids"])
            ht, ho, hc, hk = (bool(gold.intersection(row["candidate"][:5])) for row in (t,o,c,k))
            counts["teacher_only_vs_original"] += ht and not ho
            counts["teacher_only_recovered_by_control"] += ht and not ho and hc
            counts["teacher_only_recovered_by_kd"] += ht and not ho and hk
            counts["teacher_miss_control_hit_kd_miss"] += not ht and hc and not hk
        transfer[seed].update(counts)
    output = {"primary": primary, "exposure": exposure, "inventory": inventory, "summary": summary,
              "transfer": transfer, "synthetic_review_draft": review_cases(primary, fixture, args.seeds)}
    if args.continuity:
        historical = read_split(VALIDATION)
        sample = set(validation_fixture(historical, 42, 300)[0])
        output["continuity_only"] = evaluate_group(paths, historical, {"historical": sample.__contains__,
            "supplementary": lambda q: q not in sample}, reference_pool_pairs=pairs, encoder=encode)
    publish_json(args.output, output)


if __name__ == "__main__":
    main()
