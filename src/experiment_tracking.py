"""Member 3: everything that talks to MLflow."""
import tempfile
from pathlib import Path

import mlflow
import mlflow.pytorch
import yaml

from .dataset import make_loader
from .evaluate import compute_metrics, customer_scores, plot_loss, select_threshold, window_errors
from .model import build_model, save_model
from .train import set_seed, train_model


def load_config(path="configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def setup_mlflow(cfg):
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])


def log_pytorch_model(model, example):
    mlflow.pytorch.log_model(model, name="model", input_example=example,
                             serialization_format="pickle",
                             )


def run_experiment(name, params, splits, scaler, cfg) -> float:
    """Train one configuration as one MLflow run. Returns validation PR-AUC."""
    set_seed(cfg["seed"])
    window = cfg["data"]["window"]
    with mlflow.start_run(run_name=name, tags={"stage": "search"}):
        mlflow.log_params({**params, "loss": "masked_mse", "seed": cfg["seed"],
                           **{f"data_{k}": v for k, v in cfg["data"].items()},
                           "train_windows": len(splits["train"].windows),
                           "scaler_std": scaler["std"]})
        model = build_model(params, window)
        train_loader = make_loader(splits["train"], params["batch_size"], shuffle=True)
        # Validation LOSS uses normal customers only, matching what the model learns.
        val = splits["val"]
        normal = val.labels[val.owner] == 0
        val_normal = type(val)(val.windows[normal], val.mask[normal], val.owner[normal],
                               val.labels, val.ids)
        model, history = train_model(
            model, train_loader, make_loader(val_normal, 2048), params,
            on_epoch=lambda e, t, v: mlflow.log_metrics({"train_loss": t, "val_loss": v}, step=e))

        errors = window_errors(model, val)
        scores = customer_scores(errors, val.owner, len(val.labels), params["score"])
        threshold = select_threshold(scores, val.labels, cfg["threshold_percentile"])
        metrics = compute_metrics(scores, val.labels, threshold)
        mlflow.log_metrics({
            **{f"val_{k}": float(v) for k, v in metrics.items()},
            "best_val_loss": min(history["val_loss"]),
            "val_error_mean": float(errors.mean()), "val_error_std": float(errors.std()),
            "threshold": threshold, "train_seconds": history["seconds"]})
        with tempfile.TemporaryDirectory() as tmp:
            save_model(Path(tmp) / "model.pt", model, params, window, scaler)
            mlflow.log_artifact(str(Path(tmp) / "model.pt"), artifact_path="checkpoint")
        plot_loss(history)
        mlflow.log_artifact("results/figures/loss_curves.png")
        mlflow.log_dict(cfg, "config.yaml")
        print(f"{name}: val PR-AUC {metrics['pr_auc']:.4f}  ROC-AUC {metrics['roc_auc']:.4f}")
        return metrics["pr_auc"]
