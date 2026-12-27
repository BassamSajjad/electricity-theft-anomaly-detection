"""Member 1: clean, normalise and cut consumption into fixed-length windows."""
from dataclasses import dataclass

import numpy as np

from .data_loader import load_data, sample_customers, split_customers


@dataclass
class Split:
    windows: np.ndarray  # (N, window) scaled consumption, missing days = 0
    mask: np.ndarray     # (N, window) 1 = real reading, 0 = missing
    owner: np.ndarray    # (N,) which customer (0..n_customers-1) owns each window
    labels: np.ndarray   # (n_customers,) theft flag
    ids: np.ndarray      # (n_customers,) customer id


def transform(values: np.ndarray) -> np.ndarray:
    """Remove invalid (negative) readings, then log1p to shrink extreme spikes.

    Each customer's own median is subtracted, so the model learns the *shape*
    of consumption rather than whether a house is big or small.
    """
    x = np.where(values < 0, np.nan, values)
    x = np.log1p(x)
    median = np.zeros((len(x), 1), dtype="float32")
    has_data = ~np.isnan(x).all(axis=1)
    median[has_data, 0] = np.nanmedian(x[has_data], axis=1)
    return x - median


def make_windows(x: np.ndarray, window: int, min_observed: float):
    """Cut (customers, days) into non-overlapping windows. Returns windows, mask, owner."""
    n, days = x.shape
    k = days // window
    w = x[:, :k * window].reshape(n * k, window)
    owner = np.repeat(np.arange(n), k)
    mask = ~np.isnan(w)
    keep = mask.mean(axis=1) >= min_observed
    return (np.nan_to_num(w[keep]).astype("float32"),
            mask[keep].astype("float32"), owner[keep])


def prepare_data(cfg: dict):
    """Return ({'train','val','test'} -> Split, scaler dict)."""
    d, seed = cfg["data"], cfg["seed"]
    ids, flags, values = load_data(d["path"])
    ids, flags, values = sample_customers(ids, flags, values, d["n_customers"], seed)
    parts = split_customers(flags, d["val_size"], d["test_size"], seed)

    splits, scaler = {}, None
    for name in ("train", "val", "test"):       # train first: it fits the scaler
        idx = np.array(parts[name])
        x = transform(values.iloc[idx].to_numpy())
        if name == "train":
            normal = x[flags[idx] == 0]         # fitted on normal TRAINING data only
            scaler = {"std": float(np.nanstd(normal))}
        w, m, owner = make_windows(x / scaler["std"], d["window"], d["min_observed"])
        labels, names = flags[idx], ids[idx]
        # Drop customers that have no usable window at all.
        used = np.unique(owner)
        owner = np.searchsorted(used, owner)
        splits[name] = Split(w, m, owner, labels[used], names[used])

    # The autoencoder learns "normal", so remove theft customers from training.
    tr = splits["train"]
    keep = tr.labels[tr.owner] == 0
    tr.windows, tr.mask = tr.windows[keep], tr.mask[keep]
    _, tr.owner = np.unique(tr.owner[keep], return_inverse=True)
    tr.ids, tr.labels = tr.ids[tr.labels == 0], tr.labels[tr.labels == 0]
    return splits, scaler
