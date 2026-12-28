"""Member 3: baseline + manual experiments, then an optional Optuna search.

python -m src.tuning              # the planned experiments
python -m src.tuning --optuna 8   # 8 automatic trials
"""
import argparse

from .experiment_tracking import load_config, run_experiment, setup_mlflow
from .preprocessing import prepare_data

EXPERIMENTS = {  # each changes something relative to config.yaml
    "01_dense_baseline": {},
    "02_dense_lr_0.0001": {"lr": 0.0001},
    "03_dense_latent_4": {"latent_dim": 4},
    "04_dense_batch_1024": {"batch_size": 1024},
    "05_dense_score_max": {"score": "max"},
    "06_lstm": {"model": "lstm", "epochs": 8, "lr": 0.003},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optuna", type=int, default=0, help="number of Optuna trials")
    parser.add_argument("--only", nargs="*", help="names of experiments to run")
    args = parser.parse_args()
    cfg = load_config()
    setup_mlflow(cfg)
    splits, scaler = prepare_data(cfg)

    if args.optuna:
        import optuna

        def objective(trial):
            params = {**cfg["train"], "model": "dense", "epochs": 8,
                      "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                      "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
                      "latent_dim": trial.suggest_categorical("latent_dim", [2, 4, 8, 14]),
                      "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
                      "score": trial.suggest_categorical("score", ["mean", "max", "top3"])}
            return run_experiment(f"optuna_{trial.number:02d}", params, splits, scaler, cfg)

        sampler = optuna.samplers.TPESampler(seed=cfg["seed"])
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=args.optuna)
        print("Best:", study.best_value, study.best_params)
    else:
        for name, changes in EXPERIMENTS.items():
            if not args.only or name in args.only:
                run_experiment(name, {**cfg["train"], **changes}, splits, scaler, cfg)


if __name__ == "__main__":
    main()
