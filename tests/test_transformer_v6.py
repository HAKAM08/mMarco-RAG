import random

import pytest
import torch

from scripts.acquire_mmarco_v5c import sha
from scripts.benchmark_retrieval_phase1a import TOKENIZER, metrics
from scripts.evaluate_embedding_v6 import verify_ordered_exposure
from scripts.summarize_embedding_v6b import aggregate
from scripts.train_embedding_v5 import atomic_save, load_resume
from scripts.train_embedding_v5c import checked_paths
from scripts.train_embedding_v6 import optimizer_update
from scripts.v5_common import batch_order, rank
from scripts.v6_common import CONFIGS, MODELS, embedding_record, load_v6
from src.model.transformer_v6 import TransformerEncoderV6


def test_full_seed_summary_uses_paired_queries():
    left, right = "bigru endpoint", "transformer-compact endpoint"
    evaluations = []
    for seed in (44, 45):
        query = {"query_sha256": "q", "gold_ids": ["a"], "control": ["b"], "candidate": ["a"]}
        primary = {"metrics": {left: {"Recall@5": 0.}, right: {"Recall@5": 1.}},
                   "matched_scaling": {"compact": {"paired": [{"query_rows": [query]}]}}}
        evaluations.append({"configuration": {"stage": "full", "steps": 6250, "init_seed": seed,
                                               "order_seed": seed + 4200, "dropout_seed": seed + 1000},
                            "ordered_exposure": {"full_pool_covered": True},
                            "primary": {"results": {"replacement_development": primary}}})
    summary = aggregate(evaluations, full=True, models=(left, right), pair="compact")
    assert summary["paired_recall5"]["fixed_seeds_paired_query_bootstrap"]["mean"] == 1
    assert summary["paired_recall5"]["seed_delta_sample_sd"] == 0
    evaluations[-1]["ordered_exposure"]["full_pool_covered"] = False
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(evaluations, full=True, models=(left, right), pair="compact")


def test_v6_ordered_exposure_rejects_matching_but_wrong_bitmaps():
    config = {"batch_size": 2, "steps": 2, "order_seed": 4242}
    order = batch_order(5, 4242, 0)
    consumed = bytearray([1] * 5)
    consumed[order[-1]] = 0
    checkpoint = {"consumed": bytes(consumed), "progress": {"examples": 4}}
    arms = {"bigru": checkpoint, "transformer": checkpoint}
    verified = verify_ordered_exposure(config, 5, arms)
    assert verified["unique_rows"] == 4
    assert not verified["full_pool_covered"]
    consumed[order[0]], consumed[order[-1]] = 0, 1
    checkpoint["consumed"] = bytes(consumed)
    with pytest.raises(ValueError, match="disagrees"):
        verify_ordered_exposure(config, 5, arms)


def small(**changes):
    return TransformerEncoderV6(**(dict(vocab_size=32, width=16, layers=2, heads=4,
                                       feedforward=24, output_dim=8, dropout=0.) | changes))


def test_initialization_and_architecture_validation():
    m = TransformerEncoderV6()
    assert sum(p.numel() for p in m.parameters()) == 1_330_048
    assert not torch.equal(m.layers[0].self_attn.in_proj_weight, m.layers[1].self_attn.in_proj_weight)
    assert not torch.equal(m.position.weight[0], m.position.weight[1])
    assert not torch.count_nonzero(m.embedding.weight[0])
    with pytest.raises(ValueError):
        small(width=17)


@pytest.mark.parametrize("width", [1, 17, 192])
def test_valid_tokens_invariant_to_padding_contents_and_width(width):
    torch.manual_seed(44)
    model = small().eval()
    ids = (torch.arange(width).reshape(1, -1) % 30) + 1
    input_ids = torch.cat((ids, torch.full_like(ids, 9)), dim=0)
    input_ids[1, 0] = ids[0, 0]
    lengths = torch.tensor([width, 1])
    with torch.inference_mode():
        actual = model(input_ids, lengths)
        standalone = model(ids[:, :1], torch.tensor([1]))
        input_ids[1, 1:] = 31
        altered = model(input_ids, lengths)
    torch.testing.assert_close(actual[1], standalone[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual, altered, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual.norm(dim=1), torch.ones(2))
    assert torch.isfinite(actual).all()
    with pytest.raises(ValueError):
        model(ids, torch.tensor([0]))


def test_bidirectional_attention_and_positional_signal():
    torch.manual_seed(7)
    model = small().eval()
    captured = []
    hook = model.layers[0].register_forward_hook(lambda module, inputs, out: captured.append(out.clone()))
    first, second = torch.tensor([[1, 4, 3]]), torch.tensor([[1, 4, 5]])
    with torch.inference_mode():
        model(first, torch.tensor([3]))
        model(second, torch.tensor([3]))
        model(first, torch.tensor([2]))
        model(second, torch.tensor([2]))
        a = model(first, torch.tensor([3]))
        b = model(torch.tensor([[4, 1, 3]]), torch.tensor([3]))
    hook.remove()
    assert not torch.allclose(captured[0][0, 0], captured[1][0, 0])
    torch.testing.assert_close(captured[2][0, :2], captured[3][0, :2])
    assert not torch.allclose(a, b)


@pytest.mark.parametrize("architecture", ["bigru", "transformer", "transformer-compact"])
def test_v3_objective_and_exact_resume(architecture, tmp_path):
    torch.manual_seed(44)
    config = CONFIGS[architecture] | ({"vocab_size": 20, "embedding_dim": 4, "hidden_dim": 4, "output_dim": 8}
                                     if architecture == "bigru" else
                                     {"vocab_size": 20, "width": 8, "heads": 2, "feedforward": 12, "output_dim": 8})
    row = [{"query": "q1", "positive": "p1", "negative": "n1"},
           {"query": "q2", "positive": "p2", "negative": "n2"}]
    labels = {"q1": {"p1", "n2"}, "q2": {"p2"}}
    ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
    lengths = torch.tensor([2, 3])
    inputs = [(ids, lengths), (ids + 1, lengths), (ids + 2, lengths)]
    model = MODELS[architecture](**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    first = optimizer_update(model, optimizer, inputs, row, labels)
    assert first["grad"] > 0 and first["loss"] > 0
    path = tmp_path / "resume.pt"
    payload = {"config": config, "identity": {"dataset": "frozen"}, "state_dict": model.state_dict(),
               "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
               "python_rng": random.getstate(), "consumed": b"\1\0"}
    atomic_save(payload, path)
    expected = optimizer_update(model, optimizer, inputs, row, labels)
    other = MODELS[architecture](**config)
    counterpart = torch.optim.AdamW(other.parameters(), lr=.001)
    with pytest.raises(ValueError):
        load_resume(path, other, counterpart, config, {"dataset": "changed"})
    received = load_resume(path, other, counterpart, config, payload["identity"])
    assert received["consumed"] == b"\1\0"
    actual = optimizer_update(other, counterpart, inputs, row, labels)
    assert actual["loss"] == expected["loss"]
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(("architecture", "parameter_count"),
                         [("transformer", 1_330_048), ("transformer-compact", 599_552)])
def test_transformer_checkpoint_and_embedding_identity(tmp_path, architecture, parameter_count):
    config = CONFIGS[architecture]
    model = MODELS[architecture](**config).eval()
    assert sum(p.numel() for p in model.parameters()) == parameter_count
    parameters = model.state_dict()
    tokenizer = sha(TOKENIZER)
    record = embedding_record(architecture, config, parameters, tokenizer)
    bigru = MODELS["bigru"](**CONFIGS["bigru"])
    assert record["embedding_space_id"] != embedding_record(
        "bigru", CONFIGS["bigru"], bigru.state_dict(), tokenizer)["embedding_space_id"]
    path = tmp_path / "initial.pt"
    saved = dict(architecture=architecture, max_length=192, tokenizer_sha256=tokenizer,
                 model_args=config, state_dict=parameters, initialization="random", embedding=record)
    atomic_save(saved, path)
    restored = load_v6(path)[0]
    ids, lengths = torch.tensor([[1, 2]]), torch.tensor([2])
    with torch.inference_mode():
        torch.testing.assert_close(model(ids, lengths), restored(ids, lengths), rtol=0, atol=0)
    with pytest.raises(ValueError):
        checked_paths(tmp_path, "../unapproved")
    assert batch_order(40, 4242, 0) == batch_order(40, 4242, 0)
    vectors = torch.eye(2).numpy()
    assert metrics(rank(vectors, vectors, ["a", "b"]), [{"a"}, {"b"}])["Recall@1"] == 1
