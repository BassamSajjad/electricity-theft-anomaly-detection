"""Web app: upload one customer's daily readings and get an anomaly score."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import load_model, masked_mse  # noqa: E402
from src.preprocessing import make_windows, transform  # noqa: E402

st.title("Electricity consumption anomaly detection")
st.caption("A flag means 'worth checking'. It is NOT proof of theft.")

model, ckpt = load_model(ROOT / "models" / "final_model.pt")
metrics_file = ROOT / "results" / "metrics.json"
threshold = json.loads(metrics_file.read_text())["threshold"] if metrics_file.exists() else 0.4513

upload = st.file_uploader("CSV file with two columns: date, kwh", type="csv")
sample = st.selectbox("...or try an example", ["none", "sample_1.csv", "sample_2.csv"])
source = upload or (ROOT / "app" / "samples" / sample if sample != "none" else None)
if source is None:
    st.stop()

try:
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip().str.lower()
    df["date"] = pd.to_datetime(df["date"])
    series = (pd.to_numeric(df.set_index("date")["kwh"], errors="coerce")
              .groupby(level=0).mean().sort_index().asfreq("D"))
except Exception as err:
    st.error(f"Could not read the file. It needs columns 'date' and 'kwh'. ({err})")
    st.stop()

window = ckpt["window"]
if len(series) < window:
    st.error(f"Please give at least {window} days of readings.")
    st.stop()

st.subheader("Daily consumption (kWh)")
st.line_chart(series)

x = transform(series.to_numpy(dtype="float32")[None, :]) / ckpt["scaler"]["std"]
windows, mask, _ = make_windows(x, window, 0.5)
if len(windows) == 0:
    st.error("Too many readings are missing.")
    st.stop()

with torch.no_grad():
    w, m = torch.from_numpy(windows), torch.from_numpy(mask)
    errors = masked_mse(model(w), w, m).numpy()
score = float(errors.mean())

left, right = st.columns(2)
left.metric("Anomaly score", f"{score:.3f}")
right.metric("Threshold", f"{threshold:.3f}")
if score > threshold:
    st.warning("Unusual pattern: check this customer.")
else:
    st.success("Not flagged. This does not guarantee there is no theft.")

st.subheader(f"Error for each {window}-day period")
st.bar_chart(pd.DataFrame({"error": errors}, index=np.arange(1, len(errors) + 1)))
