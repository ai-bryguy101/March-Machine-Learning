"""Smoke tests: MarchNet builds, runs a forward pass, and returns probabilities."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marchnet import MarchNet, count_parameters  # noqa: E402


def make_model():
    torch.manual_seed(0)
    return MarchNet(num_features=28, embedding_dim=64, num_attention_heads=4,
                    dropout=0.0, shrinkage=0.5).eval()


def test_forward_returns_one_probability_per_game():
    model = make_model()
    a, b = torch.randn(8, 28), torch.randn(8, 28)
    seeds = torch.randint(-15, 16, (8,))
    with torch.no_grad():
        probs = model(a, b, seeds)
    assert probs.shape[0] == 8
    assert torch.all(probs >= 0) and torch.all(probs <= 1)


def test_model_has_trainable_parameters():
    assert count_parameters(make_model()) > 0
