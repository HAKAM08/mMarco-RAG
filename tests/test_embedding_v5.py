import math
import random

import pytest
import torch
from torch.nn import functional as F

from scripts.train_embedding_v5 import atomic_save, load_resume
from scripts.train_v3_experiment import label_map, multi_positive_loss
from scripts.v5_common import batch_order, deduplicated_loss, masks, metrics, rank, read_split, split_overlap
from src.model.encoder_v2 import BiGRUEncoderV2


def make_rows():
    return [
        {"query": "A", "positive": "first", "negative": "other"},
        {"query": " a ", "positive": "second", "negative": "other"},
        {"query": "B", "positive": "other", "negative": "second"},
    ]


def test_duplicate_columns_and_known_multiple_positives():
    rows = make_rows()
    labels = label_map(rows)
    positives, allowed, signatures = masks(rows, labels)
    assert positives[0].tolist() == [True, True, False, False, False, False]
    assert allowed[0].tolist() == [True, True, True, True, True, False]
    assert allowed[2].tolist() == [True, True, True, False, False, True]
    q = torch.tensor([[1., 0.]] * 3, requires_grad=True)
    p = torch.tensor([[0., 1.]] * 3, requires_grad=True)
    n = torch.tensor([[0., 1.]] * 3, requires_grad=True)
    result = deduplicated_loss(q, p, n, positives, allowed, signatures, .1)
    # Identical logits, exactly three distinct eligible passages per anchor.
    expected = (2 * math.log(3 / 2) + math.log(3)) / 3
    assert result.item() == pytest.approx(expected)
    loss_a, _ = multi_positive_loss(q, p, n, None, rows, labels, .1, 1.)
    assert loss_a.item() != pytest.approx(expected)
    result.backward()
    assert all(torch.isfinite(tensor.grad).all() for tensor in (q, p, n))


def test_dedup_matches_v3_for_distinct_passages_and_stays_finite():
    rows = make_rows()[:2]
    rows[1] = rows[1] | {"negative": "different"}
    labels = label_map(rows)
    q = F.normalize(torch.tensor([[1., 0.], [0., 1.]]))
    p = q.flip(0)
    n = -q
    positives, allowed, sigs = masks(rows, labels)
    assert deduplicated_loss(q, p, n, positives, allowed, sigs, .0001).item() == pytest.approx(
        multi_positive_loss(q, p, n, None, rows, labels, .0001, 1.)[0].item())
    with pytest.raises(ValueError):
        deduplicated_loss(q, p, n, ~allowed, allowed, sigs, .1)
    with pytest.raises(ValueError):
        masks(rows, {})


def test_batch_order_and_split_guard(tmp_path):
    first = batch_order(100, 44, 0)
    assert first == batch_order(100, 44, 0) and first != batch_order(100, 44, 1)
    assert sorted(first) == list(range(100))
    fake = tmp_path / "test.jsonl"
    fake.write_text("Should never be parsed")
    with pytest.raises(ValueError, match="Only the pinned"):
        read_split(fake)
    rows = make_rows()
    assert split_overlap(rows[:1], rows[1:]) == {"queries": 1, "passages": 1}


def test_atomic_checkpoint_resume_restores_optimizer_rng_and_next_update(tmp_path):
    torch.manual_seed(44)
    random.seed(44)
    model = BiGRUEncoderV2(12, embedding_dim=4, hidden_dim=4, output_dim=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    ids, lengths = torch.tensor([[1, 2, 0], [3, 0, 0]]), torch.tensor([2, 1])

    def update(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        output = model(ids, lengths)
        (output[:, 0].sum() * random.random()).backward()
        optimizer.step()
        return output.detach()

    update(model, optimizer)
    path = tmp_path / "resume.pt"
    payload = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
               "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
               "config": {"arm": "A"}, "identity": {"tokenizer": "hash"}, "progress": {"step": 1}}
    atomic_save(payload, path)
    expected = update(model, optimizer)
    other = BiGRUEncoderV2(12, embedding_dim=4, hidden_dim=4, output_dim=4)
    resumed = torch.optim.AdamW(other.parameters(), lr=.001)
    with pytest.raises(ValueError, match="identical"):
        load_resume(path, other, resumed, {"arm": "B"}, payload["identity"])
    restored = load_resume(path, other, resumed, payload["config"], payload["identity"])
    assert restored["progress"]["step"] == 1
    torch.testing.assert_close(update(other, resumed), expected, rtol=0, atol=0)
    for first, second in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert not path.with_suffix(".tmp").exists()


def test_padding_normalization_and_retrieval_scoring():
    model = BiGRUEncoderV2(12, embedding_dim=4, hidden_dim=4, output_dim=4).eval()
    q = model(torch.tensor([[1, 2]]), torch.tensor([2]))
    padded = model(torch.tensor([[1, 2, 7, 8]]), torch.tensor([2]))
    torch.testing.assert_close(q, padded)
    torch.testing.assert_close(q.norm(dim=1), torch.ones(1))
    data = torch.cat((q, -q)).detach().numpy()
    assert metrics(rank(data[:1], data, ["gold", "negative"]), [{"gold"}])["Recall@1"] == 1
