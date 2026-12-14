import random

import pytest
import torch

from scripts.attention_embedding_v5b import AttentionBiGRU
from scripts.audit_embedding_v5b import count_lengths, span_rows
from scripts.benchmark_retrieval_phase1a import DEFAULT, file_digest
from scripts.train_embedding_v5 import atomic_save, load_resume
from scripts.train_v3_experiment import label_map, multi_positive_loss
from scripts.v5_common import Tokens, batch_order, load_model, read_split
from scripts.v5b_common import band_gold, manifest, research_manifest
from src.model.encoder_v2 import BiGRUEncoderV2


def test_fixed_weights_variable_caps_have_distinct_identity_and_shared_prefix():
    model, saved = load_model()
    model.eval()
    text = " Recherche documentaire et traitement du langage." * 100
    a, b = (Tokens(cap).batch([text, "Requête courte"]) for cap in (192, 256))
    assert a[1][0] == 192 and b[1][0] == 256
    assert torch.equal(a[0][0], b[0][0, :192])
    assert a[1][1] == b[1][1]
    with torch.inference_mode():
        u, v = model(*a), model(*b)
    torch.testing.assert_close(u[1], v[1], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(u[0], v[0], atol=1e-6)
    torch.testing.assert_close(v.norm(dim=1), torch.ones(2))
    m192, m256 = (manifest(saved, file_digest(DEFAULT), cap) for cap in (192, 256))
    assert m192.checkpoint_sha256 == m256.checkpoint_sha256
    assert m192.embedding_space_id != m256.embedding_space_id
    research = research_manifest(saved)
    assert research.embedding_space_id == research_manifest(saved).embedding_space_id
    assert research.embedding_space_id != research_manifest(saved | {"max_length": 256}).embedding_space_id


def test_attention_masks_padding_initializes_uniformly_and_trains():
    config = {"vocab_size": 16, "embedding_dim": 4, "hidden_dim": 4, "output_dim": 4, "dropout": 0.}
    mean = BiGRUEncoderV2(**config)
    attention = AttentionBiGRU(**config)
    attention.load_state_dict(mean.state_dict(), strict=False)
    ids, lengths = torch.tensor([[1, 2, 4], [3, 8, 9]]), torch.tensor([3, 1])
    encoded, weights = attention.encode_with_attention(ids, lengths)
    torch.testing.assert_close(weights, torch.tensor([[1/3, 1/3, 1/3], [1., 0., 0.]]))
    torch.testing.assert_close(encoded, mean(ids, lengths))
    torch.testing.assert_close(encoded.norm(dim=-1), torch.ones(2))
    encoded[:, 0].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in attention.parameters())
    assert attention.scorer.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        attention(ids, torch.tensor([0, 1]))


def test_matched_order_and_short_batches_produce_identical_updates():
    rows = [{"query": f"question {i}", "positive": f"réponse numéro {i}", "negative": f"autre {i}"}
            for i in range(4)]
    labels = label_map(rows)

    def update(cap):
        torch.manual_seed(44)
        model = BiGRUEncoderV2(8000, embedding_dim=4, hidden_dim=4, output_dim=4)
        optimizer = torch.optim.AdamW(model.parameters())
        ordered = [rows[i] for i in batch_order(len(rows), 44, 0)]
        q, p, n = [model(*batch) for batch in Tokens(cap).triplets(ordered)]
        multi_positive_loss(q, p, n, None, ordered, labels, .1, 1.)[0].backward()
        optimizer.step()
        return model.state_dict()

    a, b = update(192), update(256)
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_research_checkpoint_reload_and_cap_guard(tmp_path):
    model, saved = load_model()
    optimizer = torch.optim.AdamW(model.parameters())
    payload = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
               "config": {"sequence_cap": 256}, "identity": {"initialization": file_digest(DEFAULT)},
               "progress": {"step": 3}, "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
               "model_args": saved["model_args"], "tokenizer_sha256": saved["tokenizer_sha256"], "max_length": 256}
    payload["embedding"] = research_manifest(payload).record()
    path = tmp_path / "resume.pt"
    atomic_save(payload, path)
    with pytest.raises(ValueError, match="identical"):
        load_resume(path, model, optimizer, {"sequence_cap": 192}, payload["identity"])
    received = load_resume(path, model, optimizer, payload["config"], payload["identity"])
    assert received["progress"]["step"] == 3
    assert received["embedding"] == research_manifest(received).record()


def test_annotations_length_boundary_and_overlapping_gold(tmp_path):
    with pytest.raises(ValueError, match="Only the pinned"):
        read_split(tmp_path / "unapproved.jsonl")
    assert count_lengths([192, 256, 257])["caps"][256]["truncated_count"] == 1
    bands = band_gold({"short", "long"}, {"short": 192, "long": 257})
    assert bands["within_192"] == {"short"} and bands["over_192"] == bands["over_256"] == {"long"}
    tokenizer = Tokens(384).tokenizer
    positive = " ".join(["café"] * 193)
    items = list(span_rows([{"query": "Quel café ?", "positive": positive}], tokenizer, "train"))
    assert len(items) == 1 and items[0]["review_status"] == "unreviewed"
    first, second = items[0]["head_1_to_192"], items[0]["band_193_to_256"]
    assert first["last_token_1_based"] == 192 and second["first_token_1_based"] == 193
    assert first["text"] == positive[first["character_start"]:first["character_end"]]
