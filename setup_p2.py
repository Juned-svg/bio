import os
from pathlib import Path

base_dir = Path("BioProcess_Predict")
structure = ["datasets/raw", "datasets/processed", "datasets/trained_models", "src", "logs", "outputs"]

for folder in structure:
    (base_dir / folder).mkdir(parents=True, exist_ok=True)

files = {}
files["requirements.txt"] = "pandas>=2.0.0\nnumpy>=1.24.0\nscikit-learn>=1.3.0\njoblib>=1.3.0"

files["src/__init__.py"] = """from .preprocessing import DataPreprocessor, SensorDriftCorrector
from .features import FeatureEngineer
from .model_trainer import ModelTrainer, ModelEvaluator"""

# Preprocessing Module: Handling Drift and Outliers
files["src/preprocessing.py"] = """
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

class SensorDriftCorrector:
    def __init__(self, window_size=24):
        self.window_size = window_size
    def correct_drift(self, df, columns):
        corrected_df = df.copy()
        for col in columns:
            rolling_mean = corrected_df[col].rolling(window=self.window_size, min_periods=1, center=True).mean()
            corrected_df[col] = corrected_df[col] - rolling_mean + df[col].mean()
        return corrected_df

class DataPreprocessor:
    def __init__(self):
        self.imputer = SimpleImputer(strategy="mean")
        self.drift_corrector = SensorDriftCorrector()
    def preprocess(self, df):
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp').sort_index()
        cols = ["PH", "Temperature", "Agitation_Speed", "Feed_Rate", "Dissolved_Oxygen"]
        df[cols] = self.imputer.fit_transform(df[cols])
        df = self.drift_corrector.correct_drift(df, cols)
        return df
"""

# Feature Engineering: Rolling Windows and Lags
files["src/features.py"] = """
import pandas as pd
class FeatureEngineer:
    def engineer_features(self, df):
        cols = ["PH", "Temperature", "Agitation_Speed", "Feed_Rate", "Dissolved_Oxygen"]
        for col in cols:
            df[f"{col}_rolling_avg"] = df[col].rolling(window=12).mean()
            df[f"{col}_lag_1"] = df[col].shift(1)
        return df.dropna()
"""

# Model Trainer: Random Forest Regressor
files["src/model_trainer.py"] = """
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
class ModelTrainer:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
    def train(self, X, y):
        self.model.fit(X, y)
        return r2_score(y, self.model.predict(X))
    def save(self, path):
        joblib.dump(self.model, path)
"""

# Simulator: Generating Synthetic Process Data
files["simulate_data.py"] = """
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
"""

# Main Pipeline
files["run_pipeline.py"] = """
import pandas as pd
from pathlib import Path
from src.preprocessing import DataPreprocessor
from src.features import FeatureEngineer
from src.model_trainer import ModelTrainer

def main():
    raw_path = Path("datasets/raw/process_telemetry.csv")
    if not raw_path.exists():
        import simulate_data
        simulate_data.generate_data(raw_path)
    
    df = pd.read_csv(raw_path)
    df = DataPreprocessor().preprocess(df)
    df = FeatureEngineer().engineer_features(df)
    
    X = df.drop(columns=["Batch_Yield_Percent"])
    y = df["Batch_Yield_Percent"]
    
    trainer = ModelTrainer()
    score = trainer.train(X, y)
    trainer.save("datasets/trained_models/yield_model.joblib")
    print(f"Pipeline Complete! Training R2 Score: {score:.4f}")

if __name__ == "__main__":
    main()
"""

for filepath, content in files.items():
    with open(base_dir / filepath, "w") as f:
        f.write(content.strip())
print("BioProcess-Predict Workspace Ready!")
