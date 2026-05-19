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