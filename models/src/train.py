"""Member 2: training loop, validation loop, early stopping, checkpointing."""
import copy
import random
import time

import numpy as np
import torch

from .model import masked_mse


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, optimizer=None) -> float:
    """Training epoch if an optimizer is given, otherwise a validation pass."""
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, mask in loader:
            loss = masked_mse(model(x), x, mask).mean()
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()                    # backpropagation
                optimizer.step()                   # update the weights
            total += loss.item() * len(x)
            count += len(x)
    return total / count


def train_model(model, train_loader, val_loader, params, on_epoch=None):
    """Train, keep the weights with the lowest validation loss. Returns (model, history)."""
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
                  "rmsprop": torch.optim.RMSprop}
    optimizer = optimizers[params["optimizer"]](model.parameters(), lr=params["lr"])
    history = {"train_loss": [], "val_loss": []}
    best, best_state, bad, start = float("inf"), None, 0, time.time()
    for epoch in range(params["epochs"]):
        tl = run_epoch(model, train_loader, optimizer)
        vl = run_epoch(model, val_loader)
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        if on_epoch:
            on_epoch(epoch, tl, vl)
        print(f"  epoch {epoch + 1:2d}  train {tl:.4f}  val {vl:.4f}", flush=True)
        if vl < best:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= params["patience"]:
                break
    model.load_state_dict(best_state)
    history["seconds"] = time.time() - start
    return model, history
