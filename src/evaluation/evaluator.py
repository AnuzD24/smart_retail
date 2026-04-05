import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (mean_squared_error, r2_score,
    roc_curve, auc, precision_recall_curve)
import json
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")
COLORS = ["#2196F3","#FF5722","#4CAF50","#FF9800","#9C27B0","#00BCD4"]


def ensure_reports_dir():
    os.makedirs("reports", exist_ok=True)


def plot_demand_comparison(comparison_df, save_path="reports/demand_comparison.png"):
    ensure_reports_dir()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Demand Model Comparison", fontsize=16, fontweight="bold")
    models = comparison_df["Model"].values
    colors = COLORS[:len(models)]
    axes[0].barh(models, comparison_df["Val_RMSE"], color=colors, edgecolor="white", height=0.5)
    axes[0].set_xlabel("Val RMSE"); axes[0].set_title("Validation RMSE")
    axes[1].barh(models, comparison_df["Val_R2"], color=colors, edgecolor="white", height=0.5)
    axes[1].set_xlabel("R² Score"); axes[1].set_title("Validation R²")
    axes[1].axvline(x=0.85, color="red", linestyle="--", alpha=0.6, label="Target=0.85")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_actual_vs_predicted(y_true, y_pred, model_name, save_path="reports/actual_vs_predicted.png"):
    ensure_reports_dir()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"{model_name} — Demand Prediction Analysis", fontsize=14, fontweight="bold")
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    axes[0].scatter(y_true, y_pred, alpha=0.2, color=COLORS[0], s=8)
    mn = min(float(y_true.min()), float(y_pred.min()))
    mx = max(float(y_true.max()), float(y_pred.max()))
    axes[0].plot([mn,mx],[mn,mx],"r--",lw=2,label="Perfect")
    axes[0].set_xlabel("Actual"); axes[0].set_ylabel("Predicted"); axes[0].set_title("Actual vs Predicted")
    axes[0].text(0.05,0.92,f"R²={r2:.4f}\nRMSE={rmse:.3f}",transform=axes[0].transAxes,
                 bbox=dict(fc="white",alpha=0.8),fontsize=10)
    axes[0].legend()
    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.2, color=COLORS[1], s=8)
    axes[1].axhline(y=0, color="red", linestyle="--", lw=2)
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Residuals"); axes[1].set_title("Residual Plot")
    axes[2].hist(residuals, bins=60, color=COLORS[2], edgecolor="white", alpha=0.85)
    axes[2].axvline(x=0, color="red", linestyle="--", lw=2)
    axes[2].set_xlabel("Residual"); axes[2].set_title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_feature_importance(model, feature_names, save_path="reports/feature_importance.png", top_n=20):
    ensure_reports_dir()
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 8))
    colors_grad = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))[::-1]
    ax.barh(range(top_n), importances[indices], color=colors_grad, edgecolor="white")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([str(feature_names[i])[:40] for i in indices], fontsize=9)
    ax.invert_yaxis(); ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_anomaly_comparison(comparison_df, save_path="reports/anomaly_comparison.png"):
    ensure_reports_dir()
    metrics = ["Val_F1","Val_Precision","Val_Recall","Val_ROC_AUC"]
    labels  = ["F1 Score","Precision","Recall","ROC-AUC"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Anomaly Detection Model Comparison", fontsize=16, fontweight="bold")
    for ax, metric, label in zip(axes.flat, metrics, labels):
        if metric not in comparison_df.columns:
            continue
        bars = ax.bar(comparison_df["Model"], comparison_df[metric],
                      color=COLORS[:len(comparison_df)], edgecolor="white")
        ax.set_title(label, fontweight="bold"); ax.set_ylim(0, 1.1)
        ax.axhline(y=0.8, color="red", linestyle="--", alpha=0.6)
        for bar, v in zip(bars, comparison_df[metric]):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.02, f"{v:.3f}", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_anomaly_scores(model, X_test, y_test, save_path="reports/anomaly_scores.png"):
    ensure_reports_dir()
    if hasattr(model, "decision_function"):
        scores = -model.decision_function(X_test)
    elif hasattr(model, "score_samples"):
        scores = -model.score_samples(X_test)
    else:
        return
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Anomaly Detection Analysis", fontsize=14, fontweight="bold")
    axes[0].hist(scores[y_test==0], bins=50, alpha=0.6, color=COLORS[0], label="Normal", density=True)
    axes[0].hist(scores[y_test==1], bins=50, alpha=0.6, color=COLORS[1], label="Anomaly", density=True)
    axes[0].set_xlabel("Anomaly Score"); axes[0].set_title("Score Distribution"); axes[0].legend()
    try:
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_auc_val = auc(fpr, tpr)
        axes[1].plot(fpr, tpr, color=COLORS[2], lw=2, label=f"AUC={roc_auc_val:.4f}")
        axes[1].plot([0,1],[0,1],"r--",lw=1)
        axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR"); axes[1].set_title("ROC Curve"); axes[1].legend()
        prec, rec, _ = precision_recall_curve(y_test, scores)
        pr_auc = auc(rec, prec)
        axes[2].plot(rec, prec, color=COLORS[3], lw=2, label=f"PR AUC={pr_auc:.4f}")
        axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision"); axes[2].set_title("PR Curve"); axes[2].legend()
    except Exception:
        pass
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_data_overview(df, save_path="reports/data_overview.png"):
    ensure_reports_dir()
    fig = plt.figure(figsize=(20, 14))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.35)
    fig.suptitle("Retail Dataset Overview", fontsize=18, fontweight="bold", y=0.98)

    ax = fig.add_subplot(gs[0, 0])
    cat_sales = df.groupby("category")["units_sold"].mean().sort_values(ascending=False)
    ax.bar(cat_sales.index, cat_sales.values, color=COLORS[:len(cat_sales)], edgecolor="white")
    ax.set_title("Avg Units Sold by Category"); ax.tick_params(axis="x", rotation=30)

    ax = fig.add_subplot(gs[0, 1:])
    df2 = df.copy(); df2["ym"] = df2["date"].dt.to_period("M").astype(str)
    monthly = df2.groupby("ym")["revenue"].sum().reset_index()
    ax.plot(range(len(monthly)), monthly["revenue"], color=COLORS[0], lw=2, marker="o", ms=3)
    ax.fill_between(range(len(monthly)), monthly["revenue"], alpha=0.1, color=COLORS[0])
    ax.set_title("Monthly Revenue Trend")
    step = max(1, len(monthly)//8)
    ax.set_xticks(range(0,len(monthly),step))
    ax.set_xticklabels(monthly["ym"].iloc[::step], rotation=30, ha="right")

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(df["units_sold"], bins=50, color=COLORS[2], edgecolor="white", alpha=0.8)
    ax.set_title("Units Sold Distribution")

    ax = fig.add_subplot(gs[1, 1])
    atype = df["anomaly_type"].value_counts()
    ax.pie(atype.values, labels=atype.index, autopct="%1.1f%%", colors=COLORS[:len(atype)], startangle=90)
    ax.set_title("Anomaly Type Distribution")

    ax = fig.add_subplot(gs[1, 2])
    cols = ["units_sold","price","discount_pct","foot_traffic","temperature","shrinkage_value"]
    corr = df[[c for c in cols if c in df.columns]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size":7})
    ax.set_title("Correlation Heatmap"); ax.tick_params(axis="x", rotation=45)

    ax = fig.add_subplot(gs[2, 0])
    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    dow = df.groupby("day_of_week")["units_sold"].mean()
    ax.bar(days, [dow.get(i,0) for i in range(7)], color=COLORS[:7], edgecolor="white")
    ax.set_title("Sales by Day of Week")

    ax = fig.add_subplot(gs[2, 1])
    s = df.sample(min(2000,len(df)), random_state=42)
    ax.scatter(s["price"], s["units_sold"], alpha=0.2, color=COLORS[1], s=5)
    ax.set_xlabel("Price ($)"); ax.set_ylabel("Units Sold"); ax.set_title("Price vs Demand")

    ax = fig.add_subplot(gs[2, 2])
    seasons = ["Spring","Summer","Autumn","Winter"]
    ss = df.groupby("season")["revenue"].mean()
    ax.bar(seasons, [ss.get(s,0) for s in seasons], color=COLORS[:4], edgecolor="white")
    ax.set_title("Revenue by Season")

    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close()
    logger.info(f"Saved: {save_path}")


def generate_summary_report(demand_metadata, anomaly_metadata, save_path="reports/model_report.json"):
    ensure_reports_dir()
    report = {
        "project": "Smart Retail Loss & Demand Optimization System",
        "demand_prediction": {
            "best_model": demand_metadata.get("best_model"),
            "validation_metrics": demand_metadata.get("val_metrics"),
            "test_metrics": demand_metadata.get("test_metrics"),
        },
        "anomaly_detection": {
            "best_model": anomaly_metadata.get("best_model"),
            "validation_metrics": anomaly_metadata.get("val_metrics"),
            "test_metrics": anomaly_metadata.get("test_metrics"),
        },
    }
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved: {save_path}")
    return report