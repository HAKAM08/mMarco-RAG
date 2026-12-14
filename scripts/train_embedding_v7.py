"""Matched supervised and ranking-distilled continuation of Phase 6 endpoints."""
import argparse
import json
import re
from time import perf_counter

import torch

from scripts.acquire_mmarco_v5c import publish_json, sha, workdir
from scripts.teacher_cache_v7 import REPORTS, TEACHER_SHA, open_cache
from scripts.train_embedding_v5c import checked_paths
from scripts.train_embedding_v6 import optimizer_update, run
from scripts.benchmark_retrieval_phase1a import ROOT
from scripts.v5_common import masks
from scripts.v6_common import load_v6
from scripts.train_v3_experiment import multi_positive_loss

PILOT = REPORTS / "pilot-protocol.json"
PLAN = REPORTS / "protocol.json"


def initial_path(architecture, seed):
    if architecture == "bigru":
        name = "full-bigru-d100" + ("-s45" if seed == 45 else "")
    else:
        name = f"full-transformer-compact-d100-s{seed}"
    return ROOT / "checkpoints/v6" / name / "endpoint.pt"


def ranking_kl(student, teacher, allowed, temperature):
    student_log = (student / (.1 * temperature)).masked_fill(~allowed, -torch.inf).log_softmax(dim=1)
    teacher_log = (teacher.detach() / (.1 * temperature)).masked_fill(~allowed, -torch.inf).log_softmax(dim=1)
    teacher_log = teacher_log.masked_fill(~allowed, 0.)
    student_log = student_log.masked_fill(~allowed, 0.)
    probability = teacher_log.exp().masked_fill(~allowed, 0.)
    kl = (probability * (teacher_log - student_log)).sum(dim=1).mean()
    return kl, -(probability * teacher_log).sum(dim=1).mean()


def objective(vectors, alpha, temperature):
    def compute(q, p, n, rows, labels):
        supervised, _ = multi_positive_loss(q, p, n, None, rows, labels, .1, 1.)
        teacher, read_seconds, margin = vectors
        positive, allowed, _ = masks(rows, labels)
        student = torch.cat((q @ p.T, q @ n.T), dim=1)
        kl, entropy = ranking_kl(student, teacher, allowed, temperature)
        scaled = kl * temperature**2
        with torch.no_grad():
            t = teacher.masked_fill(~allowed, -torch.inf)
            s = student.masked_fill(~allowed, -torch.inf)
            anchors = torch.arange(len(rows))
            top = t.argmax(dim=1)
            t5, s5 = t.topk(min(5, t.shape[1])).indices, s.topk(min(5, s.shape[1])).indices
            stats = {"supervised_loss": supervised.item(), "kl": kl.item(), "scaled_kd_loss": scaled.item(),
                     "teacher_entropy": entropy.item(), "teacher_positive_margin": margin,
                     "teacher_labeled_top1": positive[anchors, top].float().mean().item(),
                     "teacher_own_negative_top1": (top == anchors + len(rows)).float().mean().item(),
                     "top1_agreement": (top == s.argmax(dim=1)).float().mean().item(),
                     "top5_overlap": (t5[:, :, None] == s5[:, None, :]).any(dim=2).float().mean().item(),
                     "teacher_access_s": read_seconds}
        return supervised if alpha == 0 else (1-alpha)*supervised + alpha*scaled, stats
    return compute


def continuation(args):
    plan_path = PILOT if args.stage == "optimization" else PLAN
    plan = json.loads(plan_path.read_text())
    path = initial_path(args.architecture, args.init_seed)
    model, saved = load_v6(path)
    train, _, _ = checked_paths(workdir(args.dataset), args.pool)
    if (saved["architecture"] != args.architecture or saved["identity"]["dataset"] != sha(train)
            or saved["progress"]["unique_examples"] != 100000 or saved["config"]["init_seed"] != args.init_seed):
        raise ValueError("Invalid student initialization")
    arrays, cache_sha = open_cache(train)

    def target(indices, alpha):
        start = perf_counter()
        q, p, n = (torch.from_numpy(array[indices]) for array in arrays)
        return objective((torch.cat((q @ p.T, q @ n.T), dim=1), perf_counter()-start,
                          ((q*p).sum(1)-(q*n).sum(1)).mean().item()), alpha, plan["temperature"])

    def update(model, optimizer, inputs, rows, labels, indices):
        return optimizer_update(model, optimizer, inputs, rows, labels, objective=target(indices, args.alpha))

    @torch.inference_mode()
    def diagnostic(model, inputs, rows, labels, indices):
        return target(indices, args.alpha)(*(model(*value) for value in inputs), rows, labels)[1]

    model.train()
    return {"plan": plan_path, "model": model, "update": update, "diagnostic": diagnostic, "reports": REPORTS,
            "identity": {"teacher": TEACHER_SHA, "teacher_cache": cache_sha, "student_checkpoint": sha(path)}}


def pilot_id(rate, arm):
    return f"bigru-s44-pilot-{round(rate * 10000)}-{arm}"


def freeze():
    plan = json.loads(PILOT.read_text())
    trials = {}
    for rate in plan["rates"]:
        runs = [json.loads((REPORTS / f"{pilot_id(rate, arm)}-{plan['steps']}-budget_completed.json").read_text())
                for arm in ("control", "kd")]
        ok = []
        for i, run_record in enumerate(runs):
            progress = run_record["progress"]
            before, after = (progress[f"training_fixture_{part}"] for part in ("initial", "final"))
            ok.append(all(row["grad"] > 0 for row in progress["history"])
                      and after["supervised_loss"] < before["supervised_loss"]
                      and (not i or after["kl"] < before["kl"]))
        trials[str(rate)] = all(ok)
    selected = max(rate for rate in plan["rates"] if trials[str(rate)])
    publish_json(PLAN, plan | {"pilot_steps": plan["steps"], "steps": 6250, "learning_rate": selected,
                               "pilot_stability": trials, "validate_every": 250})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("bigru", "transformer-compact"), default="bigru")
    parser.add_argument("--seed", type=int, choices=(44,45), default=44)
    parser.add_argument("--arm", choices=("control","kd"), default="control")
    parser.add_argument("--pilot-rate", type=float)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag", default="", help="Append a fresh tag for full-run reproductions")
    options = parser.parse_args()
    if options.freeze:
        freeze()
        return
    pilot = options.pilot_rate is not None
    if options.tag and (pilot or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", options.tag)):
        parser.error("Use a simple tag for a full-run reproduction")
    plan = json.loads((PILOT if pilot else PLAN).read_text())
    if pilot and (options.seed != 44 or options.architecture != "bigru" or options.pilot_rate not in plan["rates"]):
        parser.error("Pilot requires a predeclared rate and seed-44 BiGRU")
    run_id = (pilot_id(options.pilot_rate, options.arm) if pilot else
              f"{options.architecture}-s{options.seed}-{options.arm}")
    if options.tag:
        run_id += "-" + options.tag
    args = argparse.Namespace(architecture=options.architecture, init_seed=options.seed,
        alpha=plan["alpha"] if options.arm == "kd" else 0., distillation_temperature=plan["temperature"],
        dataset=plan["dataset"], pool=plan["main_pool"], steps=plan["steps"],
        stage="optimization" if pilot else "full", lr=options.pilot_rate if pilot else plan["learning_rate"],
        run_id=run_id,
        order_seed=plan["order_offset"]+options.seed, dropout_seed=plan["dropout_offset"]+options.seed,
        resume=options.resume, threads=plan["threads"], batch_size=plan["batch_size"], save_every=100,
        evaluate_every=plan.get("validate_every", 250))
    raise SystemExit(run(args, continuation=continuation(args)))


if __name__ == "__main__":
    main()
