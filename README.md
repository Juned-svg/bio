🧪 BioProcess-Predict: AI-Driven Yield Forecasting

BioProcess-Predict is a high-precision machine learning pipeline designed to forecast chemical batch yields in real-time bioreactor environments. As a core component of the SJ7 Pharma-AI Suite, it addresses the challenges of sensor noise and baseline shifts to provide stable, actionable predictions for R&D scientists.

🎯 Project ImpactPrediction Accuracy:

Achieved a robust $R^2$ score of 0.8496 on multivariate telemetry.Operational Stability: Developed a custom Sensor Drift Correction algorithm to neutralize baseline shifts in pH and Temperature data.Feature Engineering: Implemented Temporal Lag Transformations, allowing the model to understand historical trends within the current batch

🏗️ The ML PipelineThe system follows a structured data science workflow:
Ingestion: Loading high-frequency sensor telemetry.Preprocessing: Automated handling of missing values and outlier detection.Drift Correction: Neutralizing sensor baseline shifts using rolling statistical means.Modeling: Training a Multivariate Regression model (Random Forest/Gradient Boosting) with optimized hyperparameters.Evaluation: Scoring via MSE, MAE, and $R^2$ metrics.🛠️ Technical StackLanguage: Python 3.10+Modeling: Scikit-Learn (Random Forest, Linear Regression)Data Processing: Pandas, NumPyVisualization: Matplotlib, SeabornExecution: Jupyter Notebooks / Python Scripts

📈 Model Performance AnalyticsThe model effectively tracks the relationship between critical process parameters:MetricValueCoefficient of Determination ($R^2$)0.8496Mean Absolute Error (MAE)0.12%Feature ImportanceTemperature > pH > Agitation Speed


🔧 Installation & Usage
Clone the Repository:

Bash
git clone https://github.com/Juned-svg/BioProcess-Predict.git
Install Requirements:

Bash
pip install -r requirements.txt
Train & Predict:

Bash
python src/train_model.py
