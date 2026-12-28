"""Member 4: fast tests on made-up data (no dataset download needed). Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest
import torch

from src.dataset import make_loader
from src.evaluate import customer_scores, select_threshold
from src.model import build_model, load_model, masked_mse, save_model
from src.preprocessing import make_windows, prepare_data, transform
from src.train import train_model

P = {"model": "dense", "hidden_dim": 16, "latent_dim": 4, "dropout": 0.0, "lr": 1e-2,
     "optimizer": "adam", "epochs": 3, "patience": 3}


@pytest.fixture
def cfg(tmp_path):
    rng = np.random.default_rng(0)
    cols = [f"{d.year}/{d.month}/{d.day}" for d in pd.date_range("2014-01-01", periods=84)]
    df = pd.DataFrame(rng.gamma(2, 3, (100, 84)), columns=sorted(cols))
    df.iloc[:, :3] = np.nan
    df.insert(0, "CONS_NO", [f"c{i}" for i in range(100)])
    df.insert(1, "FLAG", [1] * 20 + [0] * 80)
    df.to_csv(tmp_path / "d.csv", index=False)
    return {"seed": 1, "data": {"path": tmp_path / "d.csv", "n_customers": None, "window": 28,
                                "min_observed": 0.5, "val_size": 0.2, "test_size": 0.2}}


def test_splits_are_valid(cfg):
    s, scaler = prepare_data(cfg)
    assert scaler["std"] > 0
    assert s["train"].labels.sum() == 0
    assert not set(s["train"].ids) & set(s["test"].ids)
    assert not set(s["val"].ids) & set(s["test"].ids)
    for part in s.values():
        assert part.windows.shape[1] == 28 and np.isfinite(part.windows).all()
        assert part.owner.max() == len(part.labels) - 1


def test_missing_and_negative_values():
    x = transform(np.array([[1.0, -5.0, np.nan, 1.0]], dtype="float32"))
    assert np.isnan(x[0, 1]) and np.isnan(x[0, 2]) and x[0, 0] == 0
    w, m, _ = make_windows(x, 4, 0.5)
    assert w.shape == (1, 4) and m.sum() == 2


@pytest.mark.parametrize("kind", ["dense", "lstm"])
def test_forward_save_load(kind, tmp_path):
    params = {**P, "model": kind}
    model = build_model(params, 28).eval()
    x = torch.randn(5, 28)
    assert model(x).shape == (5, 28)
    save_model(tmp_path / "m.pt", model, params, 28, {"std": 1.0})
    again, _ = load_model(tmp_path / "m.pt")
    assert torch.allclose(model(x), again(x))


def test_training_reduces_loss(cfg):
    s, _ = prepare_data(cfg)
    loader = make_loader(s["train"], 32, True)
    _, h = train_model(build_model(P, 28), loader, make_loader(s["val"], 64), P)
    assert np.isfinite(h["train_loss"]).all() and h["train_loss"][-1] < h["train_loss"][0]


def test_error_score_and_threshold():
    a = torch.zeros(1, 4)
    assert masked_mse(a + 2, a, torch.tensor([[1.0, 1, 0, 0]])).item() == 4
    errors, owner = np.array([1.0, 3.0, 5.0]), np.array([0, 0, 1])
    assert list(customer_scores(errors, owner, 2, "mean")) == [2, 5]
    assert list(customer_scores(errors, owner, 2, "max")) == [3, 5]
    assert select_threshold(np.array([1.0, 2, 3, 100]), np.array([0, 0, 0, 1]), 100) == 3
