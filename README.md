# Electricity Theft and Anomaly Detection (PyTorch + MLflow)

Autoencoders learn normal 28-day consumption patterns. Customers whose consumption is
reconstructed badly are flagged **for investigation**. A flag is *not* proof of theft.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```
Get the data: see `data/README.md`.

## Run (from the project root, in this order)
```bash
python -m pytest -q                                  # 6 tests, no dataset needed
python -m src.tuning                       # 6 planned experiments
python -m src.tuning --optuna 8            # 8 Optuna trials
python -m src.evaluate                     # best run -> test set -> final model logged
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://127.0.0.1:5000
```
In the UI open experiment `electricity_theft_anomaly_detection`, select runs, press **Compare**.
To start over, delete `mlflow.db` and `mlruns/`.

## Reference results (one actual run, CPU, 6,000-customer sample, seed 42)
| Run (validation set) | PR-AUC | ROC-AUC |
|---|---|---|
| 06 LSTM autoencoder (selected) | 0.200 | 0.604 |
| Best Optuna trial (dense) | 0.195 | 0.607 |
| 03 dense, latent 4 | 0.191 | 0.597 |
| 02 dense, lr 0.0001 | 0.182 | 0.592 |
| 01 dense baseline | 0.174 | 0.586 |
| 05 dense, max score | 0.143 | 0.574 |

**Final test result** (1,199 unseen customers): ROC-AUC 0.594, PR-AUC 0.126,
precision 0.18, recall 0.10, F1 0.13, 4.6% flagged. Random guessing gives PR-AUC of about 0.085.

So the model is only **modestly better than chance** and misses most labelled theft.
Validation PR-AUC was optimistic: we chose the best of 14 runs on it, and each set has few theft cases.
Your numbers may differ slightly on other hardware.

## Limitations
- Trained only on consumption shape; unusual is not the same as theft, and some theft looks normal.
- Training uses the labels to remove theft customers (semi-supervised).
- Labels may be incomplete: "normal" means not confirmed as theft.
- Splitting is customer-wise (tests unseen customers), not chronological (does not test future drift).
- Per-customer median uses that customer's whole history, so this scores past records, not live data.
- Windows with over half the days missing are dropped; missingness is not used as a signal.
- Daily data only, so there are no hour-of-day features.
