"""Build a resumable FP32 teacher cache indexed by frozen D100 row and role."""
import json
import os
from time import perf_counter

import numpy as np
import torch

from scripts.acquire_mmarco_v5c import publish_json, sha, workdir
from scripts.benchmark_retrieval_phase1a import ROOT, TOKENIZER
from scripts.train_embedding_v5c import CachedTriplets, checked_paths
from scripts.v6_common import CONFIGS, load_v6

TEACHER = ROOT / "checkpoints/v6/full-transformer-d100/endpoint.pt"
TEACHER_SHA = "57b2e39ec6995a336bc72ec36cda1256fa4975dfbe2e6a267d7e113906a1264c"
REPORTS = ROOT / "reports/phase7"
CACHE = workdir("frozen-pools") / "teacher-v7"
FILES = ("query.npy", "positive.npy", "negative.npy")


def identity(train):
    if sha(TEACHER) != TEACHER_SHA:
        raise ValueError("Teacher checkpoint fingerprint mismatch")
    return {"teacher": TEACHER_SHA, "dataset": sha(train), "tokenizer": sha(TOKENIZER),
            "architecture": CONFIGS["transformer"], "shape": [100000, 128], "dtype": "<f4",
            "sequence_cap": 192, "mapping": "D100 row ordinal per role", "normalization": "L2"}


def open_cache(train):
    manifest = json.loads((CACHE / "manifest.json").read_text())
    if manifest["identity"] != identity(train) or set(manifest["files"]) != set(FILES):
        raise ValueError("Teacher cache manifest incompatible")
    arrays = []
    for name in FILES:
        path = CACHE / name
        if sha(path) != manifest["files"][name]:
            raise ValueError("Teacher cache checksum mismatch")
        array = np.load(path, mmap_mode="r")
        if array.shape != (100000, 128) or array.dtype != np.dtype("<f4"):
            raise ValueError("Teacher cache shape or dtype mismatch")
        arrays.append(array)
    return arrays, sha(CACHE / "manifest.json")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    train, _, _ = checked_paths(workdir("frozen-pools"), "D100")
    spec = identity(train)
    if (CACHE / "manifest.json").exists():
        open_cache(train)
        return
    teacher, checkpoint = load_v6(TEACHER)
    if checkpoint["architecture"] != "transformer":
        raise ValueError("Incorrect teacher architecture")
    teacher.eval().requires_grad_(False)
    cache = CachedTriplets(workdir("frozen-pools") / "cache-D100", train, 100000)
    CACHE.mkdir(exist_ok=True)
    progress = CACHE / "progress.json"
    temp = CACHE / "progress.tmp"
    start, previous = 0, 0.
    if progress.exists():
        state = json.loads(progress.read_text())
        if state["identity"] != spec:
            raise ValueError("Partial cache identity mismatch")
        start, previous = state["rows"], state["seconds"]
    arrays = [np.lib.format.open_memmap(CACHE / name, "r+" if progress.exists() else "w+",
                                       dtype="<f4", shape=(100000, 128)) for name in FILES]
    began = perf_counter()
    for offset in range(start, 100000, 64):
        end = min(offset + 64, 100000)
        inputs, _ = cache.batch(range(offset, end))
        for target, batch in zip(arrays, inputs, strict=True):
            target[offset:end] = teacher(*batch).numpy()
        if end % 1024 == 0 or end == 100000:
            for target in arrays:
                target.flush()
            temp.write_text(json.dumps({"identity": spec, "rows": end, "seconds": previous + perf_counter()-began}))
            os.replace(temp, progress)
            if end % 8192 == 0 or end == 100000:
                print(f"Teacher cache {end}/100000 rows", flush=True)
    max_error = 0.
    for begin in (0, 12096, 40960, 99984):
        indices = list(range(begin, begin+16))
        inputs, _ = cache.batch(indices)
        q, p, n = (teacher(*batch) for batch in inputs)
        cq, cp, cn = (torch.from_numpy(array[indices]) for array in arrays)
        max_error = max(max_error, float((q @ torch.cat((p, n)).T - cq @ torch.cat((cp, cn)).T).abs().max()))
    if max_error > 1e-5:
        raise ValueError(f"Cached teacher scores differ by {max_error}")
    publish_json(CACHE / "manifest.json", {"identity": spec, "files": {n: sha(CACHE / n) for n in FILES},
                 "seconds": previous + perf_counter()-began, "bytes": sum((CACHE / n).stat().st_size for n in FILES),
                 "max_sampled_score_error": max_error})


if __name__ == "__main__":
    main()
