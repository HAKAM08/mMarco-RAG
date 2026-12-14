import math
import random
import json

import pytest
import torch

from scripts.train_embedding_v7 import objective, ranking_kl
from scripts.train_v3_experiment import multi_positive_loss
from scripts.train_embedding_v5 import atomic_save, load_resume
from scripts.train_embedding_v6 import optimizer_update
from src.model.encoder_v2 import BiGRUEncoderV2
from scripts import teacher_cache_v7


def test_cache_rejects_partial_and_incompatible_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher_cache_v7, "CACHE", tmp_path)
    monkeypatch.setattr(teacher_cache_v7, "identity", lambda _: {"teacher": "pinned"})
    with pytest.raises(FileNotFoundError):
        teacher_cache_v7.open_cache(tmp_path)
    manifest = tmp_path / "manifest.json"
    checks = {name: "unverified" for name in teacher_cache_v7.FILES}
    manifest.write_text(json.dumps({"identity": {"teacher": "stale"}, "files": checks}))
    with pytest.raises(ValueError, match="incompatible"):
        teacher_cache_v7.open_cache(tmp_path)
    manifest.write_text(json.dumps({"identity": {"teacher": "pinned"}, "files": checks}))
    for name in checks:
        (tmp_path / name).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum mismatch"):
        teacher_cache_v7.open_cache(tmp_path)


def test_teacher_to_student_kl_temperature_and_padding():
    student = torch.tensor([[.0, .0, 100.]], requires_grad=True)
    teacher = torch.tensor([[.2 * math.log(3), .0, -100.]], requires_grad=True)
    allowed = torch.tensor([[True, True, False]])
    value, entropy = ranking_kl(student, teacher, allowed, 2.)
    expected = .75 * math.log(1.5) + .25 * math.log(.5)
    assert value.item() == pytest.approx(expected, abs=1e-7)
    assert entropy.item() == pytest.approx(-.75*math.log(.75)-.25*math.log(.25))
    assert ranking_kl(teacher, teacher, allowed, 2.)[0].item() == 0.
    (4*value).backward()
    assert teacher.grad is None
    torch.testing.assert_close(student.grad, torch.tensor([[-5., 5., 0.]]))


def test_v7_supervised_control_is_original_loss_and_duplicates_are_preserved():
    rows = [{"query": "q", "positive": "p", "negative": "n"},
            {"query": "q2", "positive": "n", "negative": "p"}]
    labels = {"q": {"p"}, "q2": {"n"}}
    q = torch.eye(2, requires_grad=True)
    p, n = torch.eye(2), torch.eye(2).flip(0)
    teacher = torch.tensor([[.1, .5, .5, 1e3], [.5, .1, 1e3, .5]], requires_grad=True)
    original, _ = multi_positive_loss(q, p, n, None, rows, labels, .1, 1.)
    control, diagnostics = objective((teacher, 0., 0.), 0., 2.)(q, p, n, rows, labels)
    assert torch.equal(control, original)
    kd, _ = objective((teacher, 0., 0.), .5, 2.)(q, p, n, rows, labels)
    assert kd.item() == pytest.approx(.5*original.item() + 2*diagnostics["kl"])
    kd.backward()
    assert teacher.grad is None and torch.isfinite(q.grad).all()


@pytest.mark.parametrize("alpha", [0., .5])
def test_exact_next_update_after_resume(tmp_path, alpha):
    torch.manual_seed(81)
    model_args = dict(vocab_size=24, embedding_dim=4, hidden_dim=4, output_dim=8, dropout=.2)
    model = BiGRUEncoderV2(**model_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    ids = torch.tensor([[1, 2], [3, 4]])
    inputs = [(ids + i, torch.tensor([2, 2])) for i in range(3)]
    rows = [{"query": f"q{i}", "positive": f"p{i}", "negative": f"n{i}"} for i in range(2)]
    labels = {row["query"]: {row["positive"]} for row in rows}
    value = objective((torch.randn(2,4), 0., 0.), alpha, 2.)
    first = optimizer_update(model, optimizer, inputs, rows, labels, objective=value)
    assert first["grad"] > 0
    config, identity = {"alpha": alpha}, {"teacher_cache": "cache"}
    path = tmp_path / "resume.pt"
    atomic_save({"config": config, "identity": identity, "state_dict": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                 "python_rng": random.getstate()}, path)
    expected = optimizer_update(model, optimizer, inputs, rows, labels, objective=value)
    restored = BiGRUEncoderV2(**model_args)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=.001)
    with pytest.raises(ValueError):
        load_resume(path, restored, restored_optimizer, config, {"teacher_cache": "other"})
    load_resume(path, restored, restored_optimizer, config, identity)
    actual = optimizer_update(restored, restored_optimizer, inputs, rows, labels, objective=value)
    assert actual["loss"] == expected["loss"]
    for left, right in zip(restored.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=0., rtol=0.)
