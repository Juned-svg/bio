import pandas as pd
class FeatureEngineer:
    def engineer_features(self, df):
        cols = ["PH", "Temperature", "Agitation_Speed", "Feed_Rate", "Dissolved_Oxygen"]
        for col in cols:
            df[f"{col}_rolling_avg"] = df[col].rolling(window=12).mean()
            df[f"{col}_lag_1"] = df[col].shift(1)
        return df.dropna()