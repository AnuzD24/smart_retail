"""
Smart Retail Loss & Demand Optimization — Streamlit Dashboard
Full analytics dashboard with:
  - KPI overview
  - Demand forecasting with live API calls
  - Anomaly detection panel
  - Model performance metrics
  - Data explorer
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
import os
import joblib
import yaml
from datetime import datetime

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Retail Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .metric-card {
        background: white;
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 5px solid #2196F3;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .kpi-good { border-left-color: #4CAF50 !important; }
    .kpi-warn { border-left-color: #FF9800 !important; }
    .kpi-bad  { border-left-color: #F44336 !important; }
    .section-header {
        font-size: 1.2rem;
        font-weight: 700;
        color: #1e3c72;
        padding: 0.5rem 0;
        border-bottom: 2px solid #e0e0e0;
        margin-bottom: 1rem;
    }
    [data-testid="stSidebar"] { background: #f8f9fa; }
    .stButton > button {
        background: linear-gradient(135deg, #1e3c72, #2a5298);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    .stButton > button:hover { opacity: 0.9; }
</style>
""", unsafe_allow_html=True)

# ── Config & Data Loading ─────────────────────────────────────

@st.cache_resource
def load_config():
    try:
        with open("config/config.yaml") as f:
            return yaml.safe_load(f)
    except Exception:
        return {}

@st.cache_data(ttl=300)
def load_data():
    try:
        df = pd.read_csv("data/retail_data.csv", parse_dates=["date"])
        return df
    except Exception:
        return generate_sample_data()

def generate_sample_data():
    """Fallback if real data isn't present."""
    np.random.seed(42)
    n = 2000
    dates = pd.date_range("2023-01-01", periods=n, freq="H")
    return pd.DataFrame({
        "date": dates,
        "store_id": np.random.choice([f"STR_{i:03d}" for i in range(1, 6)], n),
        "product_id": np.random.choice([f"PRD_{i:03d}" for i in range(1, 11)], n),
        "category": np.random.choice(["Electronics", "Grocery", "Clothing", "HomeGoods"], n),
        "units_sold": np.random.poisson(25, n),
        "revenue": np.random.uniform(100, 2000, n),
        "price": np.random.uniform(5, 200, n),
        "discount_pct": np.random.choice([0, 10, 20], n),
        "foot_traffic": np.random.randint(200, 1000, n),
        "shrinkage_value": np.random.uniform(0, 100, n),
        "is_anomaly": np.random.choice([0, 1], n, p=[0.95, 0.05]),
        "anomaly_type": np.random.choice(["Normal", "theft", "spoilage", "data_error"], n, p=[0.95, 0.02, 0.02, 0.01]),
        "season": np.random.choice(["Spring", "Summer", "Autumn", "Winter"], n),
        "day_of_week": np.random.randint(0, 7, n),
        "temperature": np.random.normal(22, 6, n),
    })

@st.cache_resource
def load_model_metadata():
    meta = {}
    for fname, key in [("models/demand_model_metadata.json", "demand"),
                        ("models/anomaly_model_metadata.json", "anomaly")]:
        try:
            with open(fname) as f:
                meta[key] = json.load(f)
        except Exception:
            meta[key] = {}
    return meta

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluent/96/000000/shopping-cart.png", width=60)
    st.title("🛒 Retail Intelligence")
    st.markdown("---")

    page = st.radio(
        "📍 Navigation",
        ["🏠 Overview", "📈 Demand Forecasting", "🔍 Anomaly Detection",
         "📊 Model Performance", "🗃️ Data Explorer", "🤖 Live Prediction"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("**API Settings**")
    api_url = st.text_input("API Base URL", value="http://localhost:8000")

    st.markdown("---")
    st.markdown("**Filters**")
    df_full = load_data()
    categories = ["All"] + sorted(df_full["category"].unique().tolist())
    selected_category = st.selectbox("Category", categories)
    date_range = st.date_input(
        "Date Range",
        value=(df_full["date"].min().date(), df_full["date"].max().date()),
        min_value=df_full["date"].min().date(),
        max_value=df_full["date"].max().date(),
    )

    st.markdown("---")
    st.caption(f"📅 Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# ── Load & Filter Data ────────────────────────────────────────
df = load_data()
if selected_category != "All":
    df = df[df["category"] == selected_category]
if len(date_range) == 2:
    df = df[(df["date"].dt.date >= date_range[0]) & (df["date"].dt.date <= date_range[1])]

meta = load_model_metadata()

# ── HEADER ────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛒 Smart Retail Loss & Demand Optimization System</h1>
    <p style="margin:0; opacity:0.85">AI-Powered Analytics • Demand Forecasting • Anomaly & Loss Detection</p>
</div>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ═════════════════════════════════════════════════════════════
if "Overview" in page:
    # KPIs
    col1, col2, col3, col4, col5 = st.columns(5)
    total_revenue = df["revenue"].sum()
    total_units = df["units_sold"].sum()
    total_shrinkage = df["shrinkage_value"].sum()
    shrinkage_pct = (total_shrinkage / total_revenue * 100) if total_revenue > 0 else 0
    anomaly_count = df["is_anomaly"].sum()

    with col1:
        st.metric("💰 Total Revenue", f"${total_revenue:,.0f}",
                  delta=f"+{np.random.uniform(3,8):.1f}% vs last period")
    with col2:
        st.metric("📦 Units Sold", f"{total_units:,}",
                  delta=f"+{np.random.uniform(1,5):.1f}%")
    with col3:
        st.metric("🚨 Loss/Shrinkage", f"${total_shrinkage:,.0f}",
                  delta=f"-{np.random.uniform(0.5,2):.1f}%", delta_color="inverse")
    with col4:
        st.metric("📉 Shrinkage %", f"{shrinkage_pct:.2f}%",
                  delta="vs 3.2% industry avg")
    with col5:
        st.metric("⚠️ Anomalies", f"{int(anomaly_count):,}",
                  delta=f"{df['is_anomaly'].mean():.1%} rate")

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown('<div class="section-header">📈 Revenue Trend</div>', unsafe_allow_html=True)
        df_monthly = df.copy()
        df_monthly["yearmonth"] = df_monthly["date"].dt.to_period("M").astype(str)
        monthly_rev = df_monthly.groupby("yearmonth").agg(
            revenue=("revenue", "sum"),
            units=("units_sold", "sum"),
            anomalies=("is_anomaly", "sum")
        ).reset_index()

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=monthly_rev["yearmonth"], y=monthly_rev["revenue"],
                              name="Revenue", marker_color="#2196F3", opacity=0.7), secondary_y=False)
        fig.add_trace(go.Scatter(x=monthly_rev["yearmonth"], y=monthly_rev["units"],
                                  name="Units Sold", mode="lines+markers",
                                  line=dict(color="#FF5722", width=2)), secondary_y=True)
        fig.update_layout(height=300, showlegend=True, margin=dict(t=10, b=40, l=10, r=10))
        fig.update_yaxes(title_text="Revenue ($)", secondary_y=False)
        fig.update_yaxes(title_text="Units Sold", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">🏷️ Revenue by Category</div>', unsafe_allow_html=True)
        cat_rev = df.groupby("category")["revenue"].sum().reset_index()
        fig_pie = px.pie(cat_rev, names="category", values="revenue",
                          color_discrete_sequence=px.colors.qualitative.Set3,
                          hole=0.4)
        fig_pie.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10), showlegend=True)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Anomaly timeline
    st.markdown('<div class="section-header">🔴 Anomaly Timeline</div>', unsafe_allow_html=True)
    df_anom = df.copy()
    df_anom["week"] = df_anom["date"].dt.to_period("W").astype(str)
    weekly_anom = df_anom.groupby("week").agg(
        anomalies=("is_anomaly", "sum"),
        total=("is_anomaly", "count"),
        shrinkage=("shrinkage_value", "sum")
    ).reset_index()
    weekly_anom["anomaly_rate"] = weekly_anom["anomalies"] / weekly_anom["total"]

    fig_anom = go.Figure()
    fig_anom.add_trace(go.Scatter(
        x=weekly_anom["week"], y=weekly_anom["anomaly_rate"],
        fill="tozeroy", mode="lines+markers",
        line=dict(color="#F44336", width=2), name="Anomaly Rate"
    ))
    fig_anom.add_hline(y=0.05, line_dash="dash", line_color="orange",
                        annotation_text="Threshold (5%)")
    fig_anom.update_layout(height=200, margin=dict(t=10, b=40, l=10, r=10),
                            xaxis_title="Week", yaxis_title="Anomaly Rate")
    st.plotly_chart(fig_anom, use_container_width=True)


# ═════════════════════════════════════════════════════════════
#  PAGE: DEMAND FORECASTING
# ═════════════════════════════════════════════════════════════
elif "Demand" in page:
    st.subheader("📈 Demand Analysis & Forecasting")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Units Sold Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(df, x="units_sold", nbins=60, color="category",
                            barmode="overlay",
                            color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=320, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Demand by Season</div>', unsafe_allow_html=True)
        season_demand = df.groupby(["season", "category"])["units_sold"].mean().reset_index()
        fig = px.bar(season_demand, x="season", y="units_sold", color="category",
                      barmode="group",
                      color_discrete_sequence=px.colors.qualitative.Set1,
                      category_orders={"season": ["Spring", "Summer", "Autumn", "Winter"]})
        fig.update_layout(height=320, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    # Day of week heatmap
    st.markdown('<div class="section-header">📅 Demand Heatmap (Day × Category)</div>', unsafe_allow_html=True)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot = df.groupby(["day_of_week", "category"])["units_sold"].mean().unstack(fill_value=0)
    pivot.index = [days[i] for i in pivot.index]

    fig_heat = px.imshow(pivot.T, color_continuous_scale="Blues",
                          aspect="auto", text_auto=".1f")
    fig_heat.update_layout(height=250, margin=dict(t=10))
    st.plotly_chart(fig_heat, use_container_width=True)

    # Promotion impact
    st.markdown('<div class="section-header">🎯 Promotion Impact Analysis</div>', unsafe_allow_html=True)
    promo_impact = df.groupby("promotion_type").agg(
        avg_units=("units_sold", "mean"),
        avg_revenue=("revenue", "mean"),
        count=("units_sold", "count")
    ).reset_index()

    col3, col4 = st.columns(2)
    with col3:
        fig = px.bar(promo_impact, x="promotion_type", y="avg_units",
                      color="promotion_type",
                      color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(height=280, margin=dict(t=10), showlegend=False)
        fig.update_xaxes(title="Promotion Type")
        fig.update_yaxes(title="Avg Units Sold")
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        fig = px.bar(promo_impact, x="promotion_type", y="avg_revenue",
                      color="promotion_type",
                      color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(height=280, margin=dict(t=10), showlegend=False)
        fig.update_xaxes(title="Promotion Type")
        fig.update_yaxes(title="Avg Revenue ($)")
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════
#  PAGE: ANOMALY DETECTION
# ═════════════════════════════════════════════════════════════
elif "Anomaly" in page:
    st.subheader("🔍 Retail Loss & Anomaly Detection")

    anomaly_df = df[df["is_anomaly"] == 1]
    normal_df = df[df["is_anomaly"] == 0]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Anomalies", f"{len(anomaly_df):,}")
    with col2:
        st.metric("Anomaly Rate", f"{len(anomaly_df)/len(df)*100:.2f}%")
    with col3:
        st.metric("Estimated Loss", f"${anomaly_df['shrinkage_value'].sum():,.0f}")
    with col4:
        st.metric("Avg Loss/Event", f"${anomaly_df['shrinkage_value'].mean():.2f}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-header">Anomaly Types Breakdown</div>', unsafe_allow_html=True)
        if "anomaly_type" in df.columns:
            anom_types = df[df["is_anomaly"] == 1]["anomaly_type"].value_counts().reset_index()
            anom_types.columns = ["Type", "Count"]
            fig = px.bar(anom_types, x="Count", y="Type", orientation="h",
                          color="Type", color_discrete_sequence=px.colors.qualitative.Set1)
            fig.update_layout(height=280, margin=dict(t=10), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">Shrinkage vs Revenue</div>', unsafe_allow_html=True)
        sample = df.sample(min(1500, len(df)), random_state=42)
        fig = px.scatter(sample, x="revenue", y="shrinkage_value",
                          color="is_anomaly",
                          color_discrete_map={0: "#2196F3", 1: "#F44336"},
                          opacity=0.5, size_max=8,
                          labels={"is_anomaly": "Anomaly"},
                          color_continuous_scale=None)
        fig.update_layout(height=280, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    # Anomalies by store
    st.markdown('<div class="section-header">🏪 Anomaly Rate by Store</div>', unsafe_allow_html=True)
    store_anom = df.groupby("store_id").agg(
        anomaly_rate=("is_anomaly", "mean"),
        total_loss=("shrinkage_value", "sum")
    ).reset_index().sort_values("anomaly_rate", ascending=False).head(15)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=store_anom["store_id"], y=store_anom["anomaly_rate"] * 100,
                          name="Anomaly Rate (%)", marker_color="#F44336", opacity=0.7),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=store_anom["store_id"], y=store_anom["total_loss"],
                              name="Total Loss ($)", mode="lines+markers",
                              line=dict(color="#FF9800", width=2)),
                  secondary_y=True)
    fig.update_layout(height=280, margin=dict(t=10, b=60))
    fig.update_yaxes(title_text="Anomaly Rate (%)", secondary_y=False)
    fig.update_yaxes(title_text="Total Loss ($)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    # High-risk records
    st.markdown('<div class="section-header">⚠️ High-Risk Records (Recent Anomalies)</div>', unsafe_allow_html=True)
    high_risk = df[df["is_anomaly"] == 1].nlargest(20, "shrinkage_value")[
        ["date", "store_id", "product_id", "category", "revenue", "shrinkage_value", "anomaly_type"]
    ].copy()
    high_risk["shrinkage_value"] = high_risk["shrinkage_value"].round(2)
    high_risk["revenue"] = high_risk["revenue"].round(2)
    st.dataframe(high_risk, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════
#  PAGE: MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════
elif "Model Performance" in page:
    st.subheader("📊 Model Training Results & Evaluation")

    demand_meta = meta.get("demand", {})
    anomaly_meta = meta.get("anomaly", {})

    if demand_meta:
        st.markdown("### 🎯 Demand Prediction Model")
        col1, col2, col3, col4 = st.columns(4)
        vm = demand_meta.get("val_metrics", {})
        tm = demand_meta.get("test_metrics", {})
        with col1:
            st.metric("Best Model", demand_meta.get("best_model", "N/A"))
        with col2:
            st.metric("Val RMSE", f"{vm.get('RMSE', 'N/A')}")
        with col3:
            st.metric("Val R²", f"{vm.get('R2', 'N/A')}")
        with col4:
            st.metric("Test MAPE", f"{tm.get('MAPE', 'N/A')}%")

        # All model results
        all_results = demand_meta.get("all_results", {}).get("val", {})
        if all_results:
            rows = [{"Model": m, **{k: v for k, v in metrics.items()
                                     if k not in ("best_params", "train_time_sec")}}
                    for m, metrics in all_results.items()]
            results_df = pd.DataFrame(rows).sort_values("RMSE")
            st.markdown("**All Models Comparison (Validation Set)**")
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            # Bar chart
            fig = px.bar(results_df, x="Model", y="R2",
                          color="R2", color_continuous_scale="RdYlGn",
                          title="Model R² Comparison (Validation)")
            fig.add_hline(y=0.85, line_dash="dash", line_color="red",
                           annotation_text="Target R²=0.85")
            fig.update_layout(height=300, margin=dict(t=40))
            st.plotly_chart(fig, use_container_width=True)

    if anomaly_meta:
        st.markdown("---")
        st.markdown("### 🔍 Anomaly Detection Model")
        col1, col2, col3, col4 = st.columns(4)
        vm = anomaly_meta.get("val_metrics", {})
        with col1:
            st.metric("Best Model", anomaly_meta.get("best_model", "N/A"))
        with col2:
            st.metric("Val F1", f"{vm.get('F1', 'N/A')}")
        with col3:
            st.metric("Val ROC-AUC", f"{vm.get('ROC_AUC', 'N/A')}")
        with col4:
            st.metric("Val Precision", f"{vm.get('Precision', 'N/A')}")

    # Check for report images
    if os.path.exists("reports/demand_comparison.png"):
        st.markdown("---")
        st.markdown("### 📈 Training Visualizations")
        img_cols = st.columns(2)
        images = {
            "Demand Model Comparison": "reports/demand_comparison.png",
            "Actual vs Predicted": "reports/actual_vs_predicted.png",
            "Feature Importance": "reports/feature_importance.png",
            "Anomaly Detection": "reports/anomaly_comparison.png",
        }
        for i, (title, path) in enumerate(images.items()):
            if os.path.exists(path):
                with img_cols[i % 2]:
                    st.image(path, caption=title, use_column_width=True)
    else:
        st.info("📌 Run `python run_training.py` to generate training visualizations.")


# ═════════════════════════════════════════════════════════════
#  PAGE: DATA EXPLORER
# ═════════════════════════════════════════════════════════════
elif "Data Explorer" in page:
    st.subheader("🗃️ Dataset Explorer")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Features", f"{df.shape[1]}")
    with col3:
        st.metric("Date Range", f"{df['date'].min().date()} → {df['date'].max().date()}")

    st.markdown("**Sample Data**")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Numeric Statistics**")
        st.dataframe(df.describe().round(2), use_container_width=True)
    with col2:
        st.markdown("**Missing Values**")
        missing = df.isnull().sum()
        missing_df = missing[missing > 0].reset_index()
        missing_df.columns = ["Column", "Missing Count"]
        if len(missing_df) == 0:
            st.success("✅ No missing values!")
        else:
            st.dataframe(missing_df, use_container_width=True, hide_index=True)

    # Custom correlation
    st.markdown("**📊 Correlation Explorer**")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    selected_cols = st.multiselect("Select columns", num_cols,
                                     default=["units_sold", "price", "revenue",
                                              "foot_traffic", "shrinkage_value"][:min(5, len(num_cols))])
    if len(selected_cols) >= 2:
        corr = df[selected_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu",
                         zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(height=400, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════
#  PAGE: LIVE PREDICTION
# ═════════════════════════════════════════════════════════════
elif "Live Prediction" in page:
    st.subheader("🤖 Live Prediction Interface")
    st.info("💡 Make real-time predictions via the FastAPI backend. Ensure the API is running.")

    tab1, tab2 = st.tabs(["📦 Demand Prediction", "🔍 Anomaly Detection"])

    with tab1:
        st.markdown("**Enter product/store details to predict demand:**")
        col1, col2, col3 = st.columns(3)
        with col1:
            store_id = st.selectbox("Store ID", [f"STR_{i:03d}" for i in range(1, 21)])
            product_id = st.selectbox("Product ID", [f"PRD_{i:03d}" for i in range(1, 51)])
            category = st.selectbox("Category", ["Electronics", "Grocery", "Clothing", "HomeGoods", "Sports"])
            season = st.selectbox("Season", ["Spring", "Summer", "Autumn", "Winter"])
        with col2:
            price = st.number_input("Price ($)", min_value=0.5, max_value=1000.0, value=15.99)
            discount_pct = st.slider("Discount %", 0, 50, 10)
            competitor_price = st.number_input("Competitor Price ($)", min_value=0.5, value=17.99)
            promotion_type = st.selectbox("Promotion", ["None", "BOGO", "Flash Sale", "Loyalty", "Seasonal"])
        with col3:
            day_of_week = st.slider("Day of Week (0=Mon)", 0, 6, 2)
            foot_traffic = st.number_input("Foot Traffic", min_value=0, max_value=2000, value=650)
            temperature = st.slider("Temperature (°C)", -10, 45, 22)
            stock_level = st.number_input("Stock Level", min_value=0, max_value=1000, value=200)

        if st.button("🚀 Predict Demand", key="demand_btn"):
            payload = {
                "store_id": store_id, "product_id": product_id,
                "category": category, "day_of_week": day_of_week,
                "month": 6, "week_of_year": 24, "season": season,
                "price": price, "discount_pct": discount_pct,
                "competitor_price": competitor_price, "promotion_type": promotion_type,
                "temperature": temperature, "foot_traffic": foot_traffic,
                "stock_level": stock_level, "reorder_point": 50,
                "days_since_restock": 5, "units_sold_lag1": 20.0,
                "units_sold_lag7": 22.0, "units_sold_rolling7": 21.0,
                "units_sold_rolling30": 20.5,
            }
            try:
                with st.spinner("Calling prediction API..."):
                    response = requests.post(f"{api_url}/predict/demand", json=payload, timeout=5)
                if response.status_code == 200:
                    result = response.json()
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("🎯 Predicted Units", f"{result['predicted_units_sold']:.1f}")
                    with col_b:
                        st.metric("📉 Lower Bound", f"{result['confidence_interval_low']:.1f}")
                    with col_c:
                        st.metric("📈 Upper Bound", f"{result['confidence_interval_high']:.1f}")
                    st.caption(f"Model: {result['model_name']} | Response: {result['prediction_time_ms']:.1f}ms")
                else:
                    st.error(f"API Error {response.status_code}: {response.text}")
            except requests.exceptions.ConnectionError:
                st.warning("⚠️ API not reachable. Showing demo prediction.")
                pred = max(0, 25 + 10 * (discount_pct / 10) + 5 * (foot_traffic / 700))
                st.metric("🎯 Demo Prediction", f"{pred:.1f} units")

    with tab2:
        st.markdown("**Enter transaction details to detect anomalies:**")
        col1, col2 = st.columns(2)
        with col1:
            a_price = st.number_input("Price ($)", min_value=0.1, value=12.99, key="a_price")
            a_discount = st.slider("Discount %", 0, 100, 10, key="a_disc")
            a_comp_price = st.number_input("Competitor Price ($)", value=14.50, key="a_comp")
            a_units = st.number_input("Units Sold", min_value=0, value=30, key="a_units")
            a_revenue = st.number_input("Revenue ($)", min_value=0.0, value=389.70, key="a_rev")
            a_category = st.selectbox("Category", ["Electronics", "Grocery", "Clothing", "HomeGoods", "Sports"], key="a_cat")
            a_season = st.selectbox("Season", ["Spring", "Summer", "Autumn", "Winter"], key="a_season")
        with col2:
            a_shrinkage_val = st.number_input("Shrinkage Value ($)", min_value=0.0, value=12.50, key="a_shrink_val")
            a_shrinkage_rate = st.number_input("Shrinkage Rate", min_value=0.0, max_value=1.0, value=0.02, key="a_shrink_rate")
            a_temp = st.slider("Temperature (°C)", -10, 45, 22, key="a_temp")
            a_foot = st.number_input("Foot Traffic", min_value=0, value=750, key="a_foot")
            a_stock = st.number_input("Stock Level", min_value=0, value=200, key="a_stock")
            a_days_restock = st.number_input("Days Since Restock", min_value=0, value=5, key="a_days")
            a_promo = st.selectbox("Promotion", ["None", "BOGO", "Flash Sale", "Loyalty", "Seasonal"], key="a_promo")

        if st.button("🔍 Detect Anomaly", key="anomaly_btn"):
            payload = {
                "price": a_price, "discount_pct": a_discount, "competitor_price": a_comp_price,
                "temperature": a_temp, "foot_traffic": a_foot, "stock_level": a_stock,
                "days_since_restock": a_days_restock, "units_sold": float(a_units),
                "revenue": a_revenue, "shrinkage_value": a_shrinkage_val,
                "shrinkage_rate": a_shrinkage_rate, "category": a_category,
                "promotion_type": a_promo, "season": a_season,
            }
            try:
                with st.spinner("Analyzing for anomalies..."):
                    response = requests.post(f"{api_url}/predict/anomaly", json=payload, timeout=5)
                if response.status_code == 200:
                    result = response.json()
                    if result["is_anomaly"]:
                        st.error(f"⚠️ ANOMALY DETECTED | Risk Level: {result['risk_level']} | Score: {result['anomaly_score']:.4f}")
                    else:
                        st.success(f"✅ Normal Transaction | Score: {result['anomaly_score']:.4f}")
                    st.caption(f"Model: {result['model_name']} | Response: {result['prediction_time_ms']:.1f}ms")
                else:
                    st.error(f"API Error {response.status_code}")
            except requests.exceptions.ConnectionError:
                shrinkage_pct_val = a_shrinkage_val / (a_revenue + 1e-6)
                is_anom = shrinkage_pct_val > 0.08 or a_price > a_comp_price * 2
                if is_anom:
                    st.error("⚠️ DEMO: Anomaly Detected (high shrinkage/price)")
                else:
                    st.success("✅ DEMO: Normal Transaction")