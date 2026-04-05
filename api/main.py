from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import pandas as pd
import joblib
import json
import os
import logging
import time
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    handlers=[logging.StreamHandler(), logging.FileHandler("logs/api.log", mode="a")]
)
logger = logging.getLogger("retail_api")

app = FastAPI(
    title="Smart Retail Loss & Demand Optimization API",
    version="1.0.0",
    description="ML API for demand forecasting and retail loss detection."
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

artifacts = None


def load_artifacts():
    try:
        result = {
            "demand_model":        joblib.load("models/best_demand_model.pkl"),
            "demand_preprocessor": joblib.load("models/demand_preprocessor.pkl"),
            "demand_feature_cols": joblib.load("models/demand_feature_cols.pkl"),
            "anomaly_model":        joblib.load("models/best_anomaly_model.pkl"),
            "anomaly_preprocessor": joblib.load("models/anomaly_preprocessor.pkl"),
            "anomaly_feature_cols": joblib.load("models/anomaly_feature_cols.pkl"),
        }
        with open("models/demand_model_metadata.json") as f:
            result["demand_meta"] = json.load(f)
        with open("models/anomaly_model_metadata.json") as f:
            result["anomaly_meta"] = json.load(f)
        logger.info("All models loaded successfully.")
        return result
    except FileNotFoundError as e:
        logger.error(f"Model not found: {e}. Run run_training.py first.")
        return None


@app.on_event("startup")
async def startup_event():
    global artifacts
    os.makedirs("logs", exist_ok=True)
    artifacts = load_artifacts()


class RetailRecord(BaseModel):
    store_id: str = "STR_001"
    product_id: str = "PRD_012"
    category: str = "Grocery"
    day_of_week: int = Field(2, ge=0, le=6)
    month: int = Field(7, ge=1, le=12)
    week_of_year: int = Field(28, ge=1, le=53)
    season: str = "Summer"
    price: float = Field(12.99, gt=0)
    discount_pct: float = Field(10.0, ge=0, le=100)
    competitor_price: float = Field(14.50, gt=0)
    promotion_type: str = "None"
    temperature: float = 28.5
    foot_traffic: int = Field(750, ge=0)
    stock_level: int = Field(200, ge=0)
    reorder_point: int = Field(50, ge=0)
    days_since_restock: int = Field(5, ge=0)
    units_sold_lag1: float = 20.0
    units_sold_lag7: float = 20.0
    units_sold_rolling7: float = 20.0
    units_sold_rolling30: float = 20.0


class AnomalyRecord(BaseModel):
    price: float = Field(12.99, gt=0)
    discount_pct: float = Field(10.0, ge=0, le=100)
    competitor_price: float = Field(14.50, gt=0)
    temperature: float = 28.5
    foot_traffic: int = Field(750, ge=0)
    stock_level: int = Field(200, ge=0)
    days_since_restock: int = Field(5, ge=0)
    units_sold: float = 30.0
    revenue: float = 389.70
    shrinkage_value: float = 12.50
    shrinkage_rate: float = Field(0.02, ge=0, le=1)
    category: str = "Grocery"
    promotion_type: str = "None"
    season: str = "Summer"


class BatchRequest(BaseModel):
    records: List[RetailRecord]


def engineer_for_api(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])
    df["price_vs_competitor"] = df["price"] - df.get("competitor_price", df["price"])
    df["price_ratio"] = df["price"] / (df.get("competitor_price", df["price"]) + 1e-6)
    df["effective_discount"] = df.get("discount_pct", 0) / 100
    df["price_per_unit"] = df["price"] * (1 - df["effective_discount"])
    df["stock_urgency"] = (df.get("stock_level", 100) < df.get("reorder_point", 50)).astype(int)
    df["stock_ratio"] = df.get("stock_level", 100) / (df.get("reorder_point", 50) + 1e-6)
    r7 = float(df.get("units_sold_rolling7", pd.Series([20.0])).iloc[0])
    df["days_to_stockout"] = (df.get("stock_level", 100) / (r7 / 7 + 1e-6)).clip(0, 365)
    df["demand_trend"] = df.get("units_sold_rolling7", 20) - df.get("units_sold_rolling30", 20)
    df["demand_volatility"] = df.get("units_sold_lag7", 20) / (df.get("units_sold_rolling30", 20) + 1e-6)
    rev = df.get("revenue", df["price"] * 30)
    df["revenue_per_unit"] = rev / (df.get("units_sold", 30) + 1e-6)
    df["margin_pct"] = (rev * 0.4) / (rev + 1e-6) * 100
    shrink = df.get("shrinkage_value", rev * 0.01)
    df["shrinkage_pct"] = shrink / (rev + 1e-6)
    df["high_shrinkage"] = (df["shrinkage_pct"] > 0.05).astype(int)
    day = int(df["day_of_week"].iloc[0])
    mon = int(df["month"].iloc[0])
    wk  = int(df.get("week_of_year", pd.Series([28])).iloc[0])
    df["day_sin"]   = np.sin(2 * np.pi * day / 7)
    df["day_cos"]   = np.cos(2 * np.pi * day / 7)
    df["month_sin"] = np.sin(2 * np.pi * mon / 12)
    df["month_cos"] = np.cos(2 * np.pi * mon / 12)
    df["week_sin"]  = np.sin(2 * np.pi * wk / 52)
    df["week_cos"]  = np.cos(2 * np.pi * wk / 52)
    promo = str(df.get("promotion_type", pd.Series(["None"])).iloc[0])
    df["promo_discount_interaction"] = (int(promo != "None")) * df.get("discount_pct", 0)
    df["weekend_promo"] = int(day >= 5) * int(promo != "None")
    df["traffic_price"] = df.get("foot_traffic", 700) * df["price_ratio"]
    return df


@app.get("/health")
async def health():
    return {"status": "healthy" if artifacts else "degraded",
            "models_loaded": artifacts is not None,
            "timestamp": datetime.utcnow().isoformat()}


@app.get("/model/info")
async def model_info():
    if not artifacts:
        raise HTTPException(503, "Models not loaded.")
    return {"demand_model": artifacts["demand_meta"]["best_model"],
            "demand_val_metrics": artifacts["demand_meta"]["val_metrics"],
            "anomaly_model": artifacts["anomaly_meta"]["best_model"],
            "anomaly_val_metrics": artifacts["anomaly_meta"]["val_metrics"]}


@app.post("/predict/demand")
async def predict_demand(record: RetailRecord):
    if not artifacts:
        raise HTTPException(503, "Models not loaded.")
    start = time.time()
    try:
        df = engineer_for_api(record.dict())
        feature_cols = artifacts["demand_feature_cols"]
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        X_proc = artifacts["demand_preprocessor"].transform(df[feature_cols])
        pred = float(max(0, artifacts["demand_model"].predict(X_proc)[0]))
        elapsed = (time.time() - start) * 1000
        return {"predicted_units_sold": round(pred, 2),
                "confidence_interval_low": round(pred * 0.85, 2),
                "confidence_interval_high": round(pred * 1.15, 2),
                "model_name": artifacts["demand_meta"]["best_model"],
                "prediction_time_ms": round(elapsed, 2),
                "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/predict/anomaly")
async def predict_anomaly(record: AnomalyRecord):
    if not artifacts:
        raise HTTPException(503, "Models not loaded.")
    start = time.time()
    try:
        df = pd.DataFrame([record.dict()])
        df["price_vs_competitor"] = df["price"] - df["competitor_price"]
        df["price_ratio"] = df["price"] / (df["competitor_price"] + 1e-6)
        df["stock_ratio"] = df["stock_level"] / 50
        df["demand_volatility"] = 1.0
        df["days_to_stockout"] = (df["stock_level"] / (df["units_sold"] / 7 + 1e-6)).clip(0, 365)
        df["shrinkage_pct"] = df["shrinkage_value"] / (df["revenue"] + 1e-6)
        df["margin_pct"] = (df["revenue"] * 0.4) / (df["revenue"] + 1e-6) * 100
        feature_cols = artifacts["anomaly_feature_cols"]
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        X_proc = artifacts["anomaly_preprocessor"].transform(df[feature_cols])
        raw_pred = artifacts["anomaly_model"].predict(X_proc)[0]
        is_anomaly = bool(raw_pred == -1)
        if hasattr(artifacts["anomaly_model"], "decision_function"):
            score = float(-artifacts["anomaly_model"].decision_function(X_proc)[0])
        elif hasattr(artifacts["anomaly_model"], "score_samples"):
            score = float(-artifacts["anomaly_model"].score_samples(X_proc)[0])
        else:
            score = 1.0 if is_anomaly else 0.0
        score_norm = min(max((score + 0.5), 0.0), 1.0)
        risk = "HIGH" if score_norm > 0.7 else "MEDIUM" if score_norm > 0.4 else "LOW"
        elapsed = (time.time() - start) * 1000
        return {"is_anomaly": is_anomaly, "anomaly_score": round(score_norm, 4),
                "risk_level": risk, "model_name": artifacts["anomaly_meta"]["best_model"],
                "prediction_time_ms": round(elapsed, 2),
                "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/predict/batch")
async def predict_batch(batch: BatchRequest):
    if not artifacts:
        raise HTTPException(503, "Models not loaded.")
    start = time.time()
    results = []
    for i, record in enumerate(batch.records):
        try:
            df = engineer_for_api(record.dict())
            feature_cols = artifacts["demand_feature_cols"]
            for col in feature_cols:
                if col not in df.columns:
                    df[col] = 0
            X_proc = artifacts["demand_preprocessor"].transform(df[feature_cols])
            pred = float(max(0, artifacts["demand_model"].predict(X_proc)[0]))
            results.append({"index": i, "store_id": record.store_id,
                             "product_id": record.product_id,
                             "predicted_units_sold": round(pred, 2), "status": "success"})
        except Exception as e:
            results.append({"index": i, "status": "error", "message": str(e)})
    elapsed = (time.time() - start) * 1000
    return {"results": results, "total": len(batch.records),
            "successful": sum(1 for r in results if r.get("status") == "success"),
            "total_time_ms": round(elapsed, 2)}




if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)