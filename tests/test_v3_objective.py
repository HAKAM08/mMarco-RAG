"""Loss/masking tests (PyTorch only); run: python -m pytest tests/test_v3_objective.py -q"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_v3_experiment.py"
spec = importlib.util.spec_from_file_location("train_v3_experiment", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_multiple_positives_count_in_numerator():
    rows = [
        {"query": "same question", "positive": "right one", "negative": "wrong one", "hard_negative": None},
        {"query": "same question", "positive": "right two", "negative": "wrong two", "hard_negative": None},
    ]
    positives = module.label_map(rows)
    q = torch.tensor([[1.0, 0], [1.0, 0]], requires_grad=True)
    p = torch.tensor([[1.0, 0], [1.0, 0]])
    n = torch.tensor([[-1.0, 0], [-1.0, 0]])
    loss, correct = module.multi_positive_loss(q, p, n, None, rows, positives, 0.1, 0.25)
    assert torch.isfinite(loss) and loss.item() < 1e-5
    assert correct == 2
    loss.backward()
    assert q.grad is not None


def test_mined_candidate_increases_loss_when_close_to_query():
    rows = [{"query": "question", "positive": "good", "negative": "bad",
             "hard_negative": "unjudged"}]
    relevant = module.label_map(rows)
    q = torch.tensor([[1.0, 0.]])
    p = torch.tensor([[1.0, 0.]])
    n = torch.tensor([[-1.0, 0.]])
    h = torch.tensor([[1.0, 0.]])
    control, _ = module.multi_positive_loss(q, p, n, None, rows, relevant, .1, .25)
    mined, _ = module.multi_positive_loss(q, p, n, h, rows, relevant, .1, .25)
    assert 0 <= control.item() < mined.item()


def test_missing_mined_candidate_is_masked():
    rows = [{"query": "question", "positive": "good", "negative": "bad", "hard_negative": None}]
    relevant = module.label_map(rows)
    q = torch.tensor([[1.0, 0.]])
    p = torch.tensor([[1.0, 0.]])
    n = torch.tensor([[-1.0, 0.]])
    control, _ = module.multi_positive_loss(q, p, n, None, rows, relevant, .1, .25)
    mined, _ = module.multi_positive_loss(q, p, n, n, rows, relevant, .1, .25)
    torch.testing.assert_close(mined, control)


def test_known_positive_passage_is_not_treated_as_mined_negative():
    rows = [{"query": "question", "positive": "good", "negative": "bad",
             "hard_negative": "also good"}]
    relevant = {"question": {"good", "also good"}}
    q = torch.tensor([[1.0, 0.]])
    p = torch.tensor([[1.0, 0.]])
    n = torch.tensor([[-1.0, 0.]])
    h = torch.tensor([[1.0, 0.]])
    control, _ = module.multi_positive_loss(q, p, n, None, rows, relevant, .1, .25)
    mined, _ = module.multi_positive_loss(q, p, n, h, rows, relevant, .1, .25)
    torch.testing.assert_close(mined, control)


def test_normalization_recognizes_same_question():
    rows = [{"query": "  ÉTÉ ", "positive": "Oui", "negative": "Non", "hard_negative": None}]
    labels = module.label_map(rows)
    assert labels == {"été": {"oui"}}
