import numpy as np
import pandas as pd
from pathlib import Path
def generate_data(path):
    np.random.seed(42)
    ts = pd.date_range(start="2026-05-01", periods=1000, freq="15min")
    df = pd.DataFrame({
        "timestamp": ts,
        "PH": np.random.normal(7.2, 0.1, 1000),
        "Temperature": np.random.normal(37, 0.5, 1000),
        "Agitation_Speed": np.random.normal(200, 10, 1000) + np.arange(1000)*0.01,
        "Feed_Rate": np.random.normal(1.2, 0.05, 1000),
        "Dissolved_Oxygen": np.random.normal(40, 2, 1000),
        "Batch_Yield_Percent": np.random.uniform(80, 98, 1000)
    })
    df.to_csv(path, index=False)
if __name__ == "__main__":
    generate_data(Path("datasets/raw/process_telemetry.csv"))