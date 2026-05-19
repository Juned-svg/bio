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