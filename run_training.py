import numpy as np
import pandas as pd
import joblib
import yaml
import logging
import os

print("Starting simple training script...")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_data(path):
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    logger.info(f"Loaded {len(df)} rows, {df.shape[1]} columns")
    return df

def simple_train_demand_model(df):
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score

    # Simple feature selection
    features = ["price", "discount_pct", "competitor_price", "temperature", "foot_traffic"]
    target = "units_sold"

    # Prepare data
    X = df[features].fillna(df[features].median())
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    logger.info(f"Model trained - RMSE: {rmse:.4f}, R²: {r2:.4f}")

    return model, {"RMSE": rmse, "R2": r2}

def simple_train_anomaly_model(df):
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import f1_score, precision_score, recall_score

    # Simple feature selection
    features = ["price", "discount_pct", "competitor_price", "temperature", "foot_traffic", "units_sold"]

    # Prepare data
    X = df[features].fillna(df[features].median())
    y = df["is_anomaly"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train only on normal data
    X_train_normal = X_train[y_train == 0]

    # Train model with higher contamination
    model = IsolationForest(contamination=0.08, random_state=42, n_estimators=100)
    model.fit(X_train_normal)

    # Evaluate
    y_pred = model.predict(X_test)
    y_pred = np.where(y_pred == -1, 1, 0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)

    logger.info(f"Anomaly model trained - F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")

    return model, {"F1": f1, "Precision": precision, "Recall": recall}

def main():
    config = load_config()
    logger.info("Starting simple model training pipeline...")

    # Load data
    df = load_data(config["paths"]["data_raw"])

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Train demand model
    logger.info("Training demand prediction model...")
    demand_model, demand_metrics = simple_train_demand_model(df)
    joblib.dump(demand_model, "models/best_demand_model.pkl")
    logger.info("Demand model saved.")

    # Train anomaly model
    logger.info("Training anomaly detection model...")
    anomaly_model, anomaly_metrics = simple_train_anomaly_model(df)
    joblib.dump(anomaly_model, "models/best_anomaly_model.pkl")
    logger.info("Anomaly model saved.")

    logger.info("Model training completed successfully!")
    logger.info(f"Demand model metrics: {demand_metrics}")
    logger.info(f"Anomaly model metrics: {anomaly_metrics}")

if __name__ == "__main__":
    main()
