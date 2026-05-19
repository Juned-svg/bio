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