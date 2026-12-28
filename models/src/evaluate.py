"""Member 4: anomaly scores, threshold, metrics, plots and the final model run."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .model import load_model, masked_mse

FIG = Path("results/figures")


def window_errors(model, split, batch_size=2048) -> np.ndarray:
    model.eval()
    x, m = torch.from_numpy(split.windows), torch.from_numpy(split.mask)
    with torch.no_grad():
        return np.concatenate([masked_mse(model(a), a, b).numpy()
                               for a, b in zip(x.split(batch_size), m.split(batch_size))])


def customer_scores(errors, owner, n, method="mean") -> np.ndarray:
    """Combine each customer's window errors into one anomaly score."""
    out = np.empty(n)
    for i in range(n):
        e = np.sort(errors[owner == i])
        out[i] = e.mean() if method == "mean" else e[-1] if method == "max" else e[-3:].mean()
    return out


def select_threshold(val_scores, val_labels, percentile) -> float:
    """Percentile of NORMAL validation customers. Test data is never used."""
    return float(np.percentile(val_scores[val_labels == 0], percentile))


def compute_metrics(scores, labels, threshold) -> dict:
    flagged = scores > threshold
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "pr_auc": average_precision_score(labels, scores),
        "precision": precision_score(labels, flagged, zero_division=0),
        "recall": recall_score(labels, flagged, zero_division=0),
        "f1": f1_score(labels, flagged, zero_division=0),
        "flagged_pct": 100 * float(flagged.mean()),
        "theft_rate_pct": 100 * float(labels.mean()),     # what random guessing achieves
    }


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=120)
    plt.close()


def plot_loss(history, name="loss_curves.png"):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    for key in ("train_loss", "val_loss"):
        plt.plot(history[key], label=key)
    plt.xlabel("epoch"); plt.ylabel("masked MSE"); plt.legend()
    save_fig(name)


def make_plots(model, split, errors, scores, threshold):
    FIG.mkdir(parents=True, exist_ok=True)
    flagged = scores > threshold

    plt.figure(figsize=(7, 4))
    plt.hist(np.log10(errors + 1e-6), bins=80)
    plt.xlabel("log10 reconstruction error (test windows)"); plt.ylabel("windows")
    save_fig("error_distribution.png")

    plt.figure(figsize=(7, 4))
    bins = np.linspace(0, np.percentile(scores, 99), 50)
    for flag, label in ((0, "labelled normal"), (1, "labelled theft")):
        plt.hist(scores[split.labels == flag], bins=bins, alpha=.6, density=True, label=label)
    plt.axvline(threshold, color="red", ls="--", label="threshold")
    plt.xlabel("customer anomaly score"); plt.legend()
    save_fig("threshold.png")

    ConfusionMatrixDisplay.from_predictions(split.labels, flagged.astype(int),
                                            display_labels=["normal", "theft"])
    save_fig("confusion_matrix.png")

    # Consumption over time (scaled), with the worst windows highlighted.
    window = split.windows.shape[1]
    order = np.argsort(scores)
    fig, axes = plt.subplots(4, 1, figsize=(10, 9))
    picks = [(order[-1], "flagged"), (order[-2], "flagged"),
             (order[len(order) // 2], "typical"), (order[len(order) // 3], "typical")]
    for ax, (cust, kind) in zip(axes, picks):
        rows = split.owner == cust
        real = np.where(split.mask[rows] == 1, split.windows[rows], np.nan).ravel()
        with torch.no_grad():
            rebuilt = model(torch.from_numpy(split.windows[rows])).numpy().ravel()
        ax.plot(real, lw=.8, label="actual")
        ax.plot(rebuilt, lw=.8, label="reconstruction")
        ax.set_title(f"{kind} customer (label={split.labels[cust]}), {rows.sum()} x {window} days")
    axes[0].legend()
    save_fig("customer_patterns.png")


def plot_run_comparison(runs):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 4))
    plt.barh(runs["tags.mlflow.runName"], runs["metrics.val_pr_auc"])
    plt.xlabel("validation PR-AUC (higher is better)")
    save_fig("run_comparison.png")


def main():
    """Pick the best run by validation PR-AUC, then evaluate it ONCE on the test set."""
    import mlflow

    from .experiment_tracking import load_config, log_pytorch_model, setup_mlflow
    from .preprocessing import prepare_data

    cfg = load_config()
    setup_mlflow(cfg)
    runs = mlflow.search_runs(experiment_names=[cfg["experiment"]],
                              filter_string="tags.stage = 'search'",
                              order_by=["metrics.val_pr_auc DESC"])
    if runs.empty:
        sys.exit("No runs yet. Run: python -m src.tuning")
    best = runs.iloc[0]
    path = mlflow.artifacts.download_artifacts(run_id=best.run_id,
                                               artifact_path="checkpoint/model.pt")
    model, ckpt = load_model(path)
    splits, _ = prepare_data(cfg)
    method = ckpt["params"]["score"]

    scores, errors = {}, {}
    for name in ("val", "test"):
        errors[name] = window_errors(model, splits[name])
        scores[name] = customer_scores(errors[name], splits[name].owner,
                                       len(splits[name].labels), method)
    threshold = select_threshold(scores["val"], splits["val"].labels, cfg["threshold_percentile"])
    metrics = compute_metrics(scores["test"], splits["test"].labels, threshold)
    report = {"best_run": best["tags.mlflow.runName"], "run_id": best.run_id,
              "params": ckpt["params"], "threshold": threshold,
              "test_customers": int(len(splits["test"].labels)),
              **{f"test_{k}": float(v) for k, v in metrics.items()}}

    make_plots(model, splits["test"], errors["test"], scores["test"], threshold)
    plot_run_comparison(runs)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2))
    order = np.argsort(scores["test"])[::-1][:50]
    with open("results/top_flagged_customers.csv", "w") as f:
        f.write("customer_id,score,above_threshold\n")
        for i in order:
            f.write(f"{splits['test'].ids[i]},{scores['test'][i]:.4f},{scores['test'][i] > threshold}\n")

    with mlflow.start_run(run_name="final_model", tags={"stage": "final"}):
        mlflow.log_params({**ckpt["params"], "source_run": best.run_id,
                           "window": ckpt["window"], "scaler_std": ckpt["scaler"]["std"]})
        mlflow.log_metrics({"threshold": threshold,
                            **{f"test_{k}": float(v) for k, v in metrics.items()}})
        mlflow.log_artifacts("results", artifact_path="results")
        mlflow.log_artifact("configs/config.yaml")
        mlflow.log_artifact(path, artifact_path="checkpoint")
        log_pytorch_model(model, splits["test"].windows[:2])
    Path("models/final_model.pt").write_bytes(Path(path).read_bytes())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
