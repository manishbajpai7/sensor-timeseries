import os
import logging
import pickle
import pandas as pd
import numpy as np

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class FeatureEngineeringError(Exception):
    pass


# ----------------------------
# Load Preprocessed Sensor Data
# ----------------------------
def load_preprocessed_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded preprocessed sensor data: {df.shape}")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Failed to load data: {e}")


# ----------------------------
# Validate Feature Schema
# ----------------------------
def validate_schema(df: pd.DataFrame, required_cols: list):
    try:
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        logging.info("Sensor feature schema validated")
    except Exception as e:
        raise FeatureEngineeringError(f"Schema validation failed: {e}")


# ----------------------------
# Lag Features
# ----------------------------
def create_lag_features(df: pd.DataFrame, cols: list, lags: list):
    try:
        df = df.copy()
        for col in cols:
            for lag in lags:
                df[f"{col}_lag_{lag}"] = df[col].shift(lag)
        logging.info("Lag features created")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Lag feature creation failed: {e}")


# ----------------------------
# Rolling Window Features
# ----------------------------
def rolling_features(df: pd.DataFrame, cols: list, window: int):
    try:
        df = df.copy()
        for col in cols:
            df[f"{col}_roll_mean_{window}"] = df[col].rolling(window).mean()
            df[f"{col}_roll_std_{window}"] = df[col].rolling(window).std()
        logging.info("Rolling window features created")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Rolling features failed: {e}")


# ----------------------------
# Rate of Change Features
# ----------------------------
def rate_of_change(df: pd.DataFrame, cols: list):
    try:
        df = df.copy()
        for col in cols:
            df[f"{col}_roc"] = df[col].diff()
        logging.info("Rate-of-change features created")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"ROC feature failed: {e}")


# ----------------------------
# Remove Rows with NaNs (caused by lagging)
# ----------------------------
def drop_na_rows(df: pd.DataFrame):
    try:
        df = df.dropna().reset_index(drop=True)
        logging.info("Dropped NA rows after feature engineering")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Dropping NA rows failed: {e}")


# ----------------------------
# Feature Metadata
# ----------------------------
def save_feature_metadata(features: list, artifact_path: str):
    try:
        os.makedirs(artifact_path, exist_ok=True)
        path = os.path.join(artifact_path, "sensor_features.pkl")
        pickle.dump(features, open(path, "wb"))
        logging.info("Sensor feature metadata saved")
    except Exception as e:
        raise FeatureEngineeringError(f"Saving metadata failed: {e}")


# ----------------------------
# Save Engineered Data
# ----------------------------
def save_features(df: pd.DataFrame, output_path: str):
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logging.info(f"Sensor features saved to {output_path}")
    except Exception as e:
        raise FeatureEngineeringError(f"Saving features failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        INPUT_PATH = "data/sensor_processed.csv"
        OUTPUT_PATH = "data/sensor_features.csv"
        ARTIFACT_PATH = "artifacts"

        TIMESTAMP_COL = "timestamp"
        SENSOR_COLS = ["temperature", "vibration", "pressure"]

        df = load_preprocessed_data(INPUT_PATH)
        validate_schema(df, [TIMESTAMP_COL] + SENSOR_COLS)

        df = create_lag_features(df, SENSOR_COLS, lags=[1, 2, 3])
        df = rolling_features(df, SENSOR_COLS, window=5)
        df = rate_of_change(df, SENSOR_COLS)
        df = drop_na_rows(df)

        save_feature_metadata(df.columns.tolist(), ARTIFACT_PATH)
        save_features(df, OUTPUT_PATH)

        logging.info("Sensor feature engineering completed successfully")

    except FeatureEngineeringError as e:
        logging.error(f"SENSOR FEATURE ENGINEERING FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
