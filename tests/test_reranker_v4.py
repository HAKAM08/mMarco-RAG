"""Basic synthetic tests. No user dataset is required or accessed."""
import numpy as np
import pytest
import torch

from src.model.reranker_v4 import JointBiGRUReranker, pad_pairs, pair_ids
from scripts.evaluate_reranker_v4 import merge_rankings


def test_pair_builder_and_padding():
    pair, qlen = pair_ids([8, 9, 10, 11], list(range(20, 100)), separator_id=1,
                          max_query_tokens=3, max_pair_tokens=12)
    assert qlen == 3
    assert pair[:4] == [8, 9, 10, 1]
    assert len(pair) == 12
    ids, lengths, qlens = pad_pairs([(pair, qlen), ([3, 1, 5], 1)], pad_id=0)
    assert ids.shape == (2, 12)
    assert lengths.tolist() == [12, 3]
    assert qlens.tolist() == [3, 1]
    assert ids[1, 3:].eq(0).all()


def test_model_learns_and_loads_encoder_weights():
    torch.manual_seed(3)
    model = JointBiGRUReranker(vocab_size=150, embedding_dim=8, hidden_dim=6, dropout=0.0)
    source = {k: v.clone() for k, v in model.state_dict().items()
              if k.startswith('embedding.') or k.startswith('gru.')}
    with torch.no_grad():
        model.embedding.weight.add_(0.3)
    assert model.init_from_encoder_state(source) == len(source)
    assert torch.allclose(model.embedding.weight, source['embedding.weight'])
    ids, lengths, qlens = pad_pairs([([3, 4, 1, 10, 11], 2), ([5, 1, 6], 1)], 0)
    scores = model(ids, lengths, qlens)
    assert scores.shape == (2,)
    scores.sum().backward()
    assert model.gru.weight_ih_l0.grad is not None
    assert model.head[-1].weight.grad is not None


def test_reject_invalid_sequences():
    model = JointBiGRUReranker(vocab_size=150, embedding_dim=8, hidden_dim=6)
    with pytest.raises(ValueError):
        model(torch.tensor([[3, 1, 4]]), torch.tensor([3]), torch.tensor([2]))
    with pytest.raises(ValueError):
        pair_ids([4], [], 1)


def test_alpha_zero_recovers_bm25_order():
    bm25 = np.array([[3.0, 9.0, 2.0, 5.0]], dtype=np.float32)
    pool = [np.argsort(-bm25[0], kind='stable')]
    logits = [np.array([-2.0, 1.0, 3.0, 0.0], dtype=np.float32)]
    score0 = merge_rankings(bm25, pool, logits, 0.0)
    score1 = merge_rankings(bm25, pool, logits, 1.0)
    assert np.argsort(-score0[0], kind='stable').tolist() == pool[0].tolist()
    assert np.argsort(-score1[0], kind='stable').tolist() == pool[0][np.argsort(-logits[0])].tolist()
    with pytest.raises(ValueError):
        merge_rankings(bm25, pool, logits, 1.5)
