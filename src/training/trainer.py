import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
    f1_score, roc_auc_score, precision_score, recall_score)
import joblib
import yaml
import logging
import os
import json
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_demand_models(X_train, X_val, X_test, y_train, y_val, y_test, config):
    models = {
        "Ridge": (Ridge(), {"alpha": [0.01, 0.1, 1.0, 10.0]}),
        "RandomForest": (RandomForestRegressor(random_state=42, n_jobs=-1),
                         {"n_estimators": [100, 200], "max_depth": [10, 20, None]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=42),
                              {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}),
        "ExtraTrees": (ExtraTreesRegressor(random_state=42, n_jobs=-1),
                        {"n_estimators": [100, 200], "max_depth": [10, 20]}),
    }

    results = {}
    trained_models = {}

    for name, (model, params) in models.items():
        logger.info(f"Training {name}...")
        start = time.time()
        gs = GridSearchCV(model, params, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1)
        gs.fit(X_train, y_train)
        elapsed = time.time() - start
        best = gs.best_estimator_
        trained_models[name] = best

        for split_name, X_s, y_s in [("val", X_val, y_val), ("test", X_test, y_test)]:
            y_pred = best.predict(X_s)
            rmse = float(np.sqrt(mean_squared_error(y_s, y_pred)))
            mae  = float(mean_absolute_error(y_s, y_pred))
            r2   = float(r2_score(y_s, y_pred))
            mape = float(np.mean(np.abs((y_s - y_pred) / (y_s + 1e-6))) * 100)
            results.setdefault(split_name, {})[name] = {
                "RMSE": round(rmse, 4), "MAE": round(mae, 4),
                "R2": round(r2, 4), "MAPE": round(mape, 2),
                "best_params": gs.best_params_, "train_time_sec": round(elapsed, 2)
            }
        logger.info(f"  {name}: Val R²={results['val'][name]['R2']:.4f} RMSE={results['val'][name]['RMSE']:.4f}")

    best_name = min(results["val"], key=lambda n: results["val"][n]["RMSE"])
    best_model = trained_models[best_name]
    logger.info(f"Best demand model: {best_name}")

    rows = []
    for name in results["val"]:
        row = {"Model": name}
        row.update({f"Val_{k}": v for k, v in results["val"][name].items() if k not in ("best_params","train_time_sec")})
        row.update({f"Test_{k}": v for k, v in results["test"][name].items() if k not in ("best_params","train_time_sec")})
        rows.append(row)
    comparison_df = pd.DataFrame(rows).sort_values("Val_RMSE")

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_demand_model.pkl")
    meta = {
        "best_model": best_name,
        "best_params": results["val"][best_name]["best_params"],
        "val_metrics": results["val"][best_name],
        "test_metrics": results["test"][best_name],
        "all_results": results,
    }
    with open("models/demand_model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    return best_model, results, comparison_df


def evaluate_anomaly_model(model, X_eval, y_true):
    y_pred_raw = model.predict(X_eval)
    y_pred = np.where(y_pred_raw == -1, 1, 0)
    if hasattr(model, "decision_function"):
        scores = -model.decision_function(X_eval)
    elif hasattr(model, "score_samples"):
        scores = -model.score_samples(X_eval)
    else:
        scores = y_pred.astype(float)
    try:
        auc_score = roc_auc_score(y_true, scores)
    except Exception:
        auc_score = 0.5
    return {
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(auc_score), 4),
    }


def train_anomaly_models(X_train_normal, X_val, X_test, y_val, y_test, X_train_all, config):
    from itertools import product as cartesian

    candidates = {
        "IsolationForest": {
            "class": IsolationForest,
            "fixed": {"random_state": 42, "n_jobs": -1},
            "grid": {"contamination": [0.03, 0.05, 0.08], "n_estimators": [100, 200]},
        },
        "LOF": {
            "class": LocalOutlierFactor,
            "fixed": {"novelty": True, "n_jobs": -1},
            "grid": {"n_neighbors": [10, 20, 30], "contamination": [0.03, 0.05, 0.08]},
        },
    }

    results = {"val": {}, "test": {}}
    trained_models = {}

    for name, spec in candidates.items():
        logger.info(f"Training {name}...")
        best_f1, best_model, best_params = -1, None, {}
        keys = list(spec["grid"].keys())
        for combo in cartesian(*spec["grid"].values()):
            params = dict(zip(keys, combo))
            m = spec["class"](**{**spec["fixed"], **params})
            m.fit(X_train_normal)
            metrics = evaluate_anomaly_model(m, X_val, y_val)
            if metrics["F1"] > best_f1:
                best_f1, best_model, best_params = metrics["F1"], m, params
        trained_models[name] = best_model
        results["val"][name] = {**evaluate_anomaly_model(best_model, X_val, y_val), "best_params": best_params}
        results["test"][name] = {**evaluate_anomaly_model(best_model, X_test, y_test), "best_params": best_params}
        logger.info(f"  {name}: Val F1={results['val'][name]['F1']} AUC={results['val'][name]['ROC_AUC']}")

    best_name = max(results["val"], key=lambda n: results["val"][n]["F1"])
    best_model = trained_models[best_name]
    logger.info(f"Best anomaly model: {best_name}")

    rows = [{"Model": n,
             **{f"Val_{k}": v for k, v in results["val"][n].items() if k != "best_params"},
             **{f"Test_{k}": v for k, v in results["test"][n].items() if k != "best_params"}}
            for n in results["val"]]
    comparison_df = pd.DataFrame(rows).sort_values("Val_F1", ascending=False)

    joblib.dump(best_model, "models/best_anomaly_model.pkl")
    meta = {
        "best_model": best_name,
        "best_params": results["val"][best_name]["best_params"],
        "val_metrics": results["val"][best_name],
        "test_metrics": results["test"][best_name],
    }
    with open("models/anomaly_model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    return best_model, results, comparison_df