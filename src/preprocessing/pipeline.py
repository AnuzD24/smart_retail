import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import joblib
import yaml
import logging
import os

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


def engineer_features(df):
    df = df.copy()
    df["price_vs_competitor"] = df["price"] - df["competitor_price"]
    df["price_ratio"] = df["price"] / (df["competitor_price"] + 1e-6)
    df["effective_discount"] = df["discount_pct"] / 100
    df["price_per_unit"] = df["price"] * (1 - df["effective_discount"])
    df["stock_urgency"] = (df["stock_level"] < df["reorder_point"]).astype(int)
    df["stock_ratio"] = df["stock_level"] / (df["reorder_point"] + 1e-6)
    df["days_to_stockout"] = (df["stock_level"] / (df["units_sold_rolling7"] / 7 + 1e-6)).clip(0, 365)
    df["demand_trend"] = df["units_sold_rolling7"] - df["units_sold_rolling30"]
    df["demand_volatility"] = df["units_sold_lag7"] / (df["units_sold_rolling30"] + 1e-6)
    df["revenue_per_unit"] = df["revenue"] / (df["units_sold"] + 1e-6)
    df["margin_pct"] = (df["gross_profit"] / (df["revenue"] + 1e-6)) * 100
    df["shrinkage_pct"] = df["shrinkage_value"] / (df["revenue"] + 1e-6)
    df["high_shrinkage"] = (df["shrinkage_pct"] > 0.05).astype(int)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    df["promo_discount_interaction"] = (df["promotion_type"] != "None").astype(int) * df["discount_pct"]
    df["weekend_promo"] = (df["day_of_week"] >= 5).astype(int) * (df["promotion_type"] != "None").astype(int)
    df["traffic_price"] = df["foot_traffic"] * df["price_ratio"]
    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


def build_preprocessor(numerical_features, categorical_features):
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_feature_lists(df, config):
    cfg = config["preprocessing"]
    base_numerical = cfg["numerical_features"]
    base_categorical = cfg["categorical_features"]
    engineered_numerical = [
        "price_vs_competitor","price_ratio","effective_discount","price_per_unit",
        "stock_urgency","stock_ratio","days_to_stockout","demand_trend","demand_volatility",
        "revenue_per_unit","margin_pct","shrinkage_pct","high_shrinkage",
        "day_sin","day_cos","month_sin","month_cos","week_sin","week_cos",
        "promo_discount_interaction","weekend_promo","traffic_price"
    ]
    all_numerical = [f for f in base_numerical + engineered_numerical if f in df.columns]
    all_categorical = [f for f in base_categorical if f in df.columns]
    return all_numerical, all_categorical


def prepare_demand_data(df, config, save_preprocessor=True):
    cfg = config["preprocessing"]
    target = cfg["target_demand"]
    df_feat = engineer_features(df)
    df_feat = df_feat.dropna(subset=[target])
    numerical_features, categorical_features = get_feature_lists(df_feat, config)
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    feature_cols = numerical_features + categorical_features
    X = df_feat[feature_cols]
    y = df_feat[target].values
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_seed"])
    val_relative_size = cfg["val_size"] / (1 - cfg["test_size"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_relative_size, random_state=cfg["random_seed"])
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    if save_preprocessor:
        os.makedirs("models", exist_ok=True)
        joblib.dump(preprocessor, "models/demand_preprocessor.pkl")
        joblib.dump(feature_cols, "models/demand_feature_cols.pkl")
        logger.info("Demand preprocessor saved.")
    logger.info(f"Demand data split — Train: {X_train_processed.shape}, Val: {X_val_processed.shape}, Test: {X_test_processed.shape}")
    return (X_train_processed, X_val_processed, X_test_processed,
            y_train, y_val, y_test, preprocessor, feature_cols)


def prepare_anomaly_data(df, config, save_preprocessor=True):
    cfg = config["preprocessing"]
    df_feat = engineer_features(df)
    anomaly_numerical = [
        "price","discount_pct","competitor_price","temperature","foot_traffic",
        "stock_level","days_since_restock","units_sold","revenue","shrinkage_value",
        "shrinkage_rate","price_vs_competitor","stock_ratio","demand_volatility",
        "shrinkage_pct","margin_pct","days_to_stockout"
    ]
    anomaly_categorical = ["category","promotion_type","season"]
    available_numerical = [f for f in anomaly_numerical if f in df_feat.columns]
    available_categorical = [f for f in anomaly_categorical if f in df_feat.columns]
    preprocessor = build_preprocessor(available_numerical, available_categorical)
    feature_cols = available_numerical + available_categorical
    X = df_feat[feature_cols]
    y = df_feat["is_anomaly"].values
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_seed"], stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.125, random_state=cfg["random_seed"], stratify=y_temp)
    X_train_normal = X_train[y_train == 0]
    X_train_processed = preprocessor.fit_transform(X_train_normal)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    X_train_all_processed = preprocessor.transform(X_train)
    if save_preprocessor:
        joblib.dump(preprocessor, "models/anomaly_preprocessor.pkl")
        joblib.dump(feature_cols, "models/anomaly_feature_cols.pkl")
        logger.info("Anomaly preprocessor saved.")
    logger.info(f"Anomaly data split — Train(normal): {X_train_processed.shape}, Val: {X_val_processed.shape}, Test: {X_test_processed.shape}")
    return (X_train_processed, X_val_processed, X_test_processed,
            y_train, y_val, y_test, preprocessor, feature_cols, X_train_all_processed)