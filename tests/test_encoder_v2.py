import torch

from src.model.encoder_v2 import BiGRUEncoderV2
from src.training.train_v2 import batch_loss


def test_output_shape_and_normalization():
    model = BiGRUEncoderV2(vocab_size=100, dropout=0.0)
    x = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]])
    lengths = torch.tensor([3, 2])
    y = model(x, lengths)
    assert y.shape == (2, 128)
    assert torch.allclose(y.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_padding_is_ignored():
    model = BiGRUEncoderV2(vocab_size=100, dropout=0.0)
    model.eval()
    lengths = torch.tensor([2])
    a = model(torch.tensor([[7, 8]]), lengths)
    b = model(torch.tensor([[7, 8, 0, 0]]), lengths)
    assert torch.allclose(a, b, atol=1e-6)


def test_gradients_flow():
    model = BiGRUEncoderV2(vocab_size=100, dropout=0.0)
    output = model(torch.tensor([[5, 6, 7], [2, 3, 0]]), torch.tensor([3, 2]))
    loss = output.square().sum() + output[:, 0].sum()
    loss.backward()
    assert model.embedding.weight.grad is not None
    assert model.gru.weight_ih_l0.grad is not None


def test_contrastive_loss_is_finite():
    q = torch.nn.functional.normalize(torch.randn(2, 128), dim=-1)
    p = torch.nn.functional.normalize(torch.randn(2, 128), dim=-1)
    n = torch.nn.functional.normalize(torch.randn(2, 128), dim=-1)
    rows = [
        {"query": "hello", "positive": "first", "negative": "other"},
        {"query": "bonjour", "positive": "second", "negative": "different"},
    ]
    loss, correct = batch_loss(q, p, n, rows, 0.1)
    assert loss.isfinite()
    assert 0 <= correct <= 2
