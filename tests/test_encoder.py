import torch
from src.model.encoder import BiGRUEncoder
from src.training.train import make_collate, tokenize


def test_french_tokenization():
    assert tokenize("Café, l’avion est arrivé !") == ["café", "l’avion", "est", "arrivé"]


def test_encoder_shapes_and_unit_norm():
    model = BiGRUEncoder(vocab_size=12)
    tokens = torch.tensor([[2, 3, 0, 0], [4, 5, 6, 7]], dtype=torch.long)
    lengths = torch.tensor([2, 4])
    vectors = model(tokens, lengths)
    assert vectors.shape == (2, 128)
    assert torch.allclose(vectors.norm(dim=1), torch.ones(2), atol=1e-5)


def test_padding_does_not_change_embeddings():
    model = BiGRUEncoder(vocab_size=12)
    model.eval()
    short = torch.tensor([[2, 3]], dtype=torch.long)
    padded = torch.tensor([[2, 3, 0, 0, 0]], dtype=torch.long)
    length = torch.tensor([2])
    assert torch.allclose(model(short, length), model(padded, length), atol=1e-6)


def test_collate():
    vocab = {"<PAD>": 0, "<UNK>": 1, "bonjour": 2, "document": 3}
    batch = [{"query": "bonjour", "positive": "bonjour document", "negative": "autre"}]
    query, positive, negative = make_collate(vocab, 10)(batch)
    assert query[0].shape == (1, 1)
    assert positive[0].shape == (1, 2)
    assert negative[0][0, 0].item() == 1
