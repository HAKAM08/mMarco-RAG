import json
from pathlib import Path
import random

import httpx
import pytest
import torch

from scripts.acquire_mmarco_v5c import SOURCE_PLAN, fetch, sha, validate_plan, workdir
from scripts.prepare_mmarco_v5c import NearIndex, split_pools
from scripts.train_embedding_v5 import atomic_save, load_resume
from scripts.train_embedding_v5c import CachedTriplets, checked_paths, row_keys
from scripts.v5_common import Tokens, batch_order
from scripts.verify_mmarco_v5c import keys, overlap
from src.model.encoder_v2 import BiGRUEncoderV2


def example(query, positive, negative):
    return {"query": query, "positive": positive, "negative": negative}


def test_pinned_plan_and_bounded_acquisition_resume(tmp_path):
    plan = json.loads(SOURCE_PLAN.read_text())
    payload = b"example parquet mock data"
    (tmp_path / "train.parquet.partial").write_bytes(payload[:10])
    from hashlib import sha256
    plan["shards"][0].update(bytes=len(payload), sha256=sha256(payload).hexdigest())
    with pytest.raises(ValueError):
        validate_plan(plan | {"revision": "refs/convert/parquet"})

    def handler(request):
        assert plan["revision"] in request.url.path and "/french/partial/train/" in request.url.path
        assert request.headers["Range"] == "bytes=10-"
        return httpx.Response(206, headers={"Content-Range": f"bytes 10-{len(payload)-1}/{len(payload)}"},
                              content=payload[10:])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        path, transferred = fetch(tmp_path, plan, client)
        assert path.read_bytes() == payload and transferred == len(payload)-10
        assert fetch(tmp_path, plan, client)[1] == 0


def test_near_duplicate_and_protected_transitive_component():
    old = [example("question historique", "passage historique", "lien")]
    base = [example("question initiale", "premier passage", "contre exemple")]
    acquired = [example("nouveau", "lien", "pont"), example("autre nouveau", "pont", "exclu")]
    acquired += [example(f"question {i} longue abcdefgh", f"preuve alternative {i}", f"sortie divergente {i}")
                 for i in (1, 22, 333, 4444, 55555, 666666)]
    totals, dev, audit = split_pools(base, old, acquired + acquired[-1:], (1, 2, 4), 1, 42)
    assert audit["normalized_duplicates_excluded"] == 1
    assert audit["exclusions"]["old_validation_exact_component"] == 2
    assert totals[4][:len(totals[2])] == totals[2]
    assert overlap(keys(totals[4]), keys(dev)) == [0, 0]
    near = NearIndex([example("Quel est le climat tropical de l'île de Madagascar ?", "rare", "autre")])
    assert near.matches(example("Quel est le climat tropical de l'île de Madagascar !", "ailleurs", "different"))


def test_compact_cache_matches_reference_and_rejects_changed_data(tmp_path):
    rows = [example("question", "positive", "négatif"), example(" Question ", "autre", "différent")]
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    cached = CachedTriplets(tmp_path / "cache", source, len(rows))
    batches, signatures = cached.batch([1, 0])
    for (a, b), (c, d) in zip(batches, Tokens(192).triplets([rows[1], rows[0]])):
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)
    assert signatures[0]["query"] == row_keys(rows[0])[0].decode()
    assert len(cached.labels[signatures[0]["query"]]) == 2
    assert batch_order(20, 44, 0) == batch_order(20, 44, 0)
    source.write_text(source.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        CachedTriplets(tmp_path / "cache", source, len(rows))


def test_checkpoint_resume_dataset_identity_and_consumption(tmp_path):
    m = BiGRUEncoderV2(20, embedding_dim=4, hidden_dim=4, output_dim=2)
    optimizer = torch.optim.AdamW(m.parameters())
    payload = {"config": {"pool": "D50"}, "identity": {"dataset": "frozen"},
               "progress": {"step": 2}, "consumed": b"\x01\x00",
               "state_dict": m.state_dict(), "optimizer": optimizer.state_dict(),
               "torch_rng": torch.get_rng_state(), "python_rng": random.getstate()}
    target = tmp_path / "resume.pt"
    atomic_save(payload, target)
    with pytest.raises(ValueError):
        load_resume(target, m, optimizer, payload["config"], {"dataset": "other"})
    state = load_resume(target, m, optimizer, payload["config"], payload["identity"])
    assert state["progress"]["step"] == 2 and state["consumed"] == b"\x01\x00"


def test_training_rejects_arbitrary_input_before_reading(tmp_path):
    with pytest.raises(ValueError, match="frozen"):
        checked_paths(tmp_path, "../../unapproved")
    with pytest.raises(ValueError, match="simple name"):
        workdir("../processed/v2")
