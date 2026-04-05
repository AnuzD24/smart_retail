import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import yaml
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_retail_data(config):
    cfg = config["data_generation"]
    np.random.seed(cfg["random_seed"])
    n = cfg["n_samples"]
    n_stores = cfg["n_stores"]
    n_products = cfg["n_products"]

    logger.info(f"Generating {n} retail records...")

    start = pd.to_datetime(cfg["start_date"])
    end = pd.to_datetime(cfg["end_date"])
    dates = pd.to_datetime(np.random.choice(pd.date_range(start, end, freq="D"), size=n))

    day_of_week = dates.dayofweek
    month = dates.month
    week_of_year = dates.isocalendar().week.astype(int).values

    season_map = {12:"Winter",1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",
                  6:"Summer",7:"Summer",8:"Summer",9:"Autumn",10:"Autumn",11:"Autumn"}
    season = pd.Series(month).map(season_map).values

    store_ids = np.random.randint(1, n_stores + 1, size=n)
    store_id = [f"STR_{s:03d}" for s in store_ids]
    product_ids = np.random.randint(1, n_products + 1, size=n)
    product_id = [f"PRD_{p:03d}" for p in product_ids]

    categories = np.random.choice(
        ["Electronics","Grocery","Clothing","HomeGoods","Sports"],
        size=n, p=[0.15, 0.35, 0.25, 0.15, 0.10]
    )

    base_price = np.where(categories=="Electronics", np.random.uniform(50,500,n),
                 np.where(categories=="Grocery",     np.random.uniform(2,30,n),
                 np.where(categories=="Clothing",    np.random.uniform(15,120,n),
                 np.where(categories=="HomeGoods",   np.random.uniform(10,200,n),
                                                     np.random.uniform(20,150,n)))))
    discount_pct = np.random.choice([0,5,10,15,20,25,30], size=n,
                                     p=[0.50,0.10,0.15,0.10,0.08,0.04,0.03])
    price = np.round(base_price * (1 - discount_pct / 100), 2)
    competitor_price = np.round(base_price * np.random.uniform(0.85, 1.15, n), 2)

    promo_types = np.random.choice(
        ["None","BOGO","Flash Sale","Loyalty","Seasonal"],
        size=n, p=[0.55, 0.10, 0.10, 0.15, 0.10]
    )

    temperature = np.where(np.isin(season,["Summer"]), np.random.normal(32,4,n),
                  np.where(np.isin(season,["Winter"]), np.random.normal(12,5,n),
                                                        np.random.normal(22,4,n)))
    foot_traffic = (500 + 200*(day_of_week>=5).astype(int) +
                    100*(promo_types!="None").astype(int) +
                    np.random.normal(0,50,n)).clip(100,1200).astype(int)

    stock_level = np.random.randint(0, 500, n)
    reorder_point = np.random.randint(20, 100, n)
    days_since_restock = np.random.randint(0, 30, n)

    base_demand = (30
        + 15*(day_of_week>=5).astype(int)
        + 10*(promo_types!="None").astype(int)
        - 0.05*price
        + 0.02*(competitor_price-price)
        + 0.01*foot_traffic
        + 5*(season=="Summer").astype(int)
        - 3*(season=="Winter").astype(int)
        + np.random.normal(0,5,n)).clip(0)

    cat_multipliers = {"Electronics":0.4,"Grocery":2.5,"Clothing":0.9,"HomeGoods":0.7,"Sports":0.6}
    demand_multiplier = np.vectorize(cat_multipliers.get)(categories)
    units_sold = np.round(base_demand * demand_multiplier).clip(0).astype(int)

    units_sold_lag1 = np.roll(units_sold, 1)
    units_sold_lag7 = np.roll(units_sold, 7)
    units_sold_rolling7 = pd.Series(units_sold).rolling(7, min_periods=1).mean().values
    units_sold_rolling30 = pd.Series(units_sold).rolling(30, min_periods=1).mean().values

    revenue = np.round(units_sold * price, 2)
    cogs = np.round(revenue * np.random.uniform(0.45, 0.65, n), 2)
    gross_profit = np.round(revenue - cogs, 2)
    shrinkage_rate = np.random.uniform(0.001, 0.03, n)
    shrinkage_value = np.round(revenue * shrinkage_rate, 2)

    is_anomaly = np.zeros(n, dtype=int)
    anomaly_indices = np.random.choice(n, size=int(n * cfg["anomaly_rate"]), replace=False)
    is_anomaly[anomaly_indices] = 1
    anomaly_type = ["Normal"] * n

    for i in anomaly_indices:
        atype = np.random.choice(["theft","spoilage","data_error","stockout"])
        anomaly_type[i] = atype
        if atype == "theft":
            shrinkage_value[i] = revenue[i] * np.random.uniform(0.15, 0.40)
        elif atype == "spoilage":
            units_sold[i] = max(0, int(units_sold[i] * 0.1))
            revenue[i] = units_sold[i] * price[i]
        elif atype == "data_error":
            price[i] = price[i] * np.random.choice([0.1, 10.0])
        elif atype == "stockout":
            units_sold[i] = 0
            revenue[i] = 0.0

    df = pd.DataFrame({
        "date": dates, "store_id": store_id, "product_id": product_id,
        "category": categories, "day_of_week": day_of_week, "month": month,
        "week_of_year": week_of_year, "season": season, "price": price,
        "discount_pct": discount_pct, "competitor_price": competitor_price,
        "promotion_type": promo_types, "temperature": np.round(temperature,1),
        "foot_traffic": foot_traffic, "stock_level": stock_level,
        "reorder_point": reorder_point, "days_since_restock": days_since_restock,
        "units_sold": units_sold, "units_sold_lag1": units_sold_lag1,
        "units_sold_lag7": units_sold_lag7,
        "units_sold_rolling7": np.round(units_sold_rolling7,2),
        "units_sold_rolling30": np.round(units_sold_rolling30,2),
        "revenue": revenue, "cogs": cogs, "gross_profit": gross_profit,
        "shrinkage_value": shrinkage_value, "shrinkage_rate": np.round(shrinkage_rate,4),
        "is_anomaly": is_anomaly, "anomaly_type": anomaly_type,
    })

    df = df.sort_values("date").reset_index(drop=True)
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Anomaly rate: {df['is_anomaly'].mean():.2%}")
    return df


if __name__ == "__main__":
    config = load_config()
    os.makedirs("data", exist_ok=True)
    df = generate_retail_data(config)
    df.to_csv(config["paths"]["data_raw"], index=False)
    logger.info(f"Saved to {config['paths']['data_raw']}")