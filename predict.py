"""Load the model logged in MLflow and make one prediction. Run: python predict.py"""
import mlflow
import mlflow.pytorch
import torch

from src.experiment_tracking import load_config, setup_mlflow
from src.model import masked_mse
from src.preprocessing import prepare_data

cfg = load_config()
setup_mlflow(cfg)
runs = mlflow.search_runs(
    experiment_names=[cfg["experiment"]],
    filter_string="tags.stage = 'final' and attributes.status = 'FINISHED'",
    order_by=["attributes.start_time DESC"])
run = runs.iloc[0]
model = mlflow.pytorch.load_model(f"runs:/{run.run_id}/model")
model.eval()

test = prepare_data(cfg)[0]["test"]           # one real 28-day sample from the test set
x = torch.from_numpy(test.windows[:1])
mask = torch.from_numpy(test.mask[:1])
with torch.no_grad():
    rebuilt = model(x)
error = masked_mse(rebuilt, x, mask).item()
threshold = run["metrics.threshold"]

print("input shape :", tuple(x.shape))
print("output shape:", tuple(rebuilt.shape))
print(f"reconstruction error of this 28-day sample: {error:.4f}")
print(f"customer-level threshold, for reference   : {threshold:.4f}")
print("The real decision averages the errors of ALL of a customer's samples.")
