import pytest
import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def sample_config():
    return {
        "data_generation": {"n_samples": 300, "n_stores": 5, "n_products": 10,
                             "start_date": "2023-01-01", "end_date": "2023-12-31",
                             "anomaly_rate": 0.05, "random_seed": 42},
        "preprocessing": {"test_size": 0.2, "val_size": 0.1, "random_seed": 42,
                           "target_demand": "units_sold", "target_anomaly": "is_anomaly",
                           "categorical_features": ["store_id","product_id","category","day_of_week","season","promotion_type"],
                           "numerical_features": ["price","discount_pct","competitor_price","temperature",
                                                   "foot_traffic","stock_level","reorder_point","days_since_restock",
                                                   "units_sold_lag1","units_sold_lag7","units_sold_rolling7","units_sold_rolling30"]},
    }


@pytest.fixture
def sample_df(sample_config):
    from data.generate_data import generate_retail_data
    return generate_retail_data(sample_config)


class TestDataGeneration:
    def test_shape(self, sample_df, sample_config):
        assert len(sample_df) == sample_config["data_generation"]["n_samples"]

    def test_required_columns(self, sample_df):
        for col in ["date","store_id","product_id","category","units_sold","revenue","is_anomaly"]:
            assert col in sample_df.columns

    def test_no_negative_units(self, sample_df):
        assert (sample_df["units_sold"] >= 0).all()

    def test_binary_anomaly_flag(self, sample_df):
        assert set(sample_df["is_anomaly"].unique()).issubset({0, 1})


class TestFeatureEngineering:
    def test_engineered_features_present(self, sample_df):
        from src.preprocessing.pipeline import engineer_features
        df_eng = engineer_features(sample_df)
        for col in ["price_vs_competitor","stock_urgency","day_sin","day_cos","demand_trend"]:
            assert col in df_eng.columns

    def test_cyclical_encoding_range(self, sample_df):
        from src.preprocessing.pipeline import engineer_features
        df_eng = engineer_features(sample_df)
        for col in ["day_sin","day_cos","month_sin","month_cos"]:
            assert df_eng[col].between(-1.0, 1.0).all()

    def test_no_inf_values(self, sample_df):
        from src.preprocessing.pipeline import engineer_features
        df_eng = engineer_features(sample_df)
        numeric = df_eng.select_dtypes(include=np.number)
        assert not np.isinf(numeric.values).any()


class TestPreprocessingPipeline:
    def test_demand_splits_no_nan(self, sample_df, sample_config, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        os.makedirs("models", exist_ok=True)
        from src.preprocessing.pipeline import prepare_demand_data
        X_tr, X_v, X_te, *_ = prepare_demand_data(sample_df, sample_config, save_preprocessor=True)
        for arr in [X_tr, X_v, X_te]:
            assert not np.isnan(arr).any()

    def test_consistent_feature_shape(self, sample_df, sample_config, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        os.makedirs("models", exist_ok=True)
        from src.preprocessing.pipeline import prepare_demand_data
        X_tr, X_v, X_te, *_ = prepare_demand_data(sample_df, sample_config, save_preprocessor=True)
        assert X_tr.shape[1] == X_v.shape[1] == X_te.shape[1]


class TestTrainedModels:
    @pytest.mark.skipif(not os.path.exists("models/best_demand_model.pkl"),
                         reason="Trained model not found — run run_training.py first")
    def test_demand_model_loads_and_predicts(self):
        import joblib
        model = joblib.load("models/best_demand_model.pkl")
        preprocessor = joblib.load("models/demand_preprocessor.pkl")
        feature_cols = joblib.load("models/demand_feature_cols.pkl")
        dummy = pd.DataFrame(np.zeros((1, len(feature_cols))), columns=feature_cols)
        X_proc = preprocessor.transform(dummy)
        pred = model.predict(X_proc)
        assert len(pred) == 1

    @pytest.mark.skipif(not os.path.exists("models/best_anomaly_model.pkl"),
                         reason="Trained model not found — run run_training.py first")
    def test_anomaly_model_loads(self):
        import joblib
        model = joblib.load("models/best_anomaly_model.pkl")
        assert hasattr(model, "predict")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
