import os
import json
import logging
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class ModelEvaluationError(Exception):
    pass


# ----------------------------
# Load Data
# ----------------------------
def load_data(feature_path: str):
    try:
        df = pd.read_csv(feature_path)
        logging.info(f"Loaded evaluation data: {df.shape}")
        return df
    except Exception as e:
        raise ModelEvaluationError(f"Failed to load data: {e}")


# ----------------------------
# Load Model
# ----------------------------
def load_model(model_path: str):
    try:
        model = pickle.load(open(model_path, "rb"))
        logging.info("Model loaded successfully")
        return model
    except Exception as e:
        raise ModelEvaluationError(f"Failed to load model: {e}")


# ----------------------------
# Validate Time Alignment
# ----------------------------
def validate_time_series(df: pd.DataFrame, timestamp_col: str):
    try:
        if timestamp_col not in df.columns:
            raise ValueError("Timestamp column missing")

        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        if not df[timestamp_col].is_monotonic_increasing:
            raise ValueError("Timestamps are not ordered")

        logging.info("Time series validation passed")
    except Exception as e:
        raise ModelEvaluationError(f"Time validation failed: {e}")


# ----------------------------
# Generate Evaluation Target
# ----------------------------
def generate_target(df: pd.DataFrame, source_col: str):
    try:
        df = df.copy()
        df["target"] = df[source_col].shift(-1)
        df = df.dropna()
        return df
    except Exception as e:
        raise ModelEvaluationError(f"Target generation failed: {e}")


# ----------------------------
# Evaluate Metrics
# ----------------------------
def compute_metrics(y_true, y_pred):
    try:
        metrics = {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))
        }
        return metrics
    except Exception as e:
        raise ModelEvaluationError(f"Metric computation failed: {e}")


# ----------------------------
# Baseline Evaluation
# ----------------------------
def naive_baseline(y_true):
    try:
        baseline_pred = y_true.shift(1).dropna()
        y_true = y_true.iloc[1:]
        return y_true, baseline_pred
    except Exception as e:
        raise ModelEvaluationError(f"Baseline generation failed: {e}")


# ----------------------------
# Residual Analysis
# ----------------------------
def residual_analysis(y_true, y_pred):
    try:
        residuals = y_true - y_pred
        return {
            "mean_residual": residuals.mean(),
            "std_residual": residuals.std()
        }
    except Exception as e:
        raise ModelEvaluationError(f"Residual analysis failed: {e}")


# ----------------------------
# Save Evaluation Report
# ----------------------------
def save_report(report: dict, output_path: str):
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=4)
        logging.info("Evaluation report saved")
    except Exception as e:
        raise ModelEvaluationError(f"Saving report failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        FEATURE_PATH = "data/sensor_features.csv"
        MODEL_PATH = "artifacts/sensor_model.pkl"
        REPORT_PATH = "reports/sensor_evaluation.json"
        TIMESTAMP_COL = "timestamp"
        TARGET_SOURCE_COL = "temperature"

        df = load_data(FEATURE_PATH)
        validate_time_series(df, TIMESTAMP_COL)

        df = generate_target(df, TARGET_SOURCE_COL)

        X = df.drop(columns=["target", TIMESTAMP_COL])
        y = df["target"]

        model = load_model(MODEL_PATH)
        preds = model.predict(X)

        model_metrics = compute_metrics(y, preds)

        y_base_true, y_base_pred = naive_baseline(y)
        baseline_metrics = compute_metrics(y_base_true, y_base_pred)

        residual_stats = residual_analysis(y, preds)

        report = {
            "model_metrics": model_metrics,
            "baseline_metrics": baseline_metrics,
            "residual_analysis": residual_stats
        }

        save_report(report, REPORT_PATH)
        logging.info("Sensor model evaluation completed successfully")

    except ModelEvaluationError as e:
        logging.error(f"SENSOR MODEL EVALUATION FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
