import os
import pickle
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class PreprocessingError(Exception):
    pass


# ----------------------------
# Load Sensor Data
# ----------------------------
def load_sensor_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded sensor data: {df.shape}")
        return df
    except Exception as e:
        raise PreprocessingError(f"Failed to load sensor data: {e}")


# ----------------------------
# Validate Schema
# ----------------------------
def validate_sensor_schema(df: pd.DataFrame, required_cols: list):
    try:
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        logging.info("Sensor schema validation passed")
    except Exception as e:
        raise PreprocessingError(f"Schema validation failed: {e}")


# ----------------------------
# Handle Missing Values
# ----------------------------
def handle_missing_values(df: pd.DataFrame):
    try:
        df = df.copy()
        df.fillna(method="ffill", inplace=True)
        df.fillna(method="bfill", inplace=True)
        logging.info("Missing values handled")
        return df
    except Exception as e:
        raise PreprocessingError(f"Missing value handling failed: {e}")


# ----------------------------
# Outlier Treatment
# ----------------------------
def treat_outliers(df: pd.DataFrame, numeric_cols: list):
    try:
        df = df.copy()
        for col in numeric_cols:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            df[col] = np.clip(df[col], lower, upper)
        logging.info("Outliers treated")
        return df
    except Exception as e:
        raise PreprocessingError(f"Outlier treatment failed: {e}")


# ----------------------------
# Feature Engineering (Time-Based)
# ----------------------------
def create_time_features(df: pd.DataFrame, timestamp_col: str):
    try:
        df = df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df["hour"] = df[timestamp_col].dt.hour
        df["day"] = df[timestamp_col].dt.day
        df["month"] = df[timestamp_col].dt.month
        logging.info("Time-based features created")
        return df
    except Exception as e:
        raise PreprocessingError(f"Time feature creation failed: {e}")


# ----------------------------
# Scaling (Fit + Transform)
# ----------------------------
def scale_features(df: pd.DataFrame, numeric_cols: list, artifact_path: str, training=True):
    try:
        df = df.copy()
        scaler_file = os.path.join(artifact_path, "sensor_scaler.pkl")

        if training:
            scaler = RobustScaler()
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
            pickle.dump(scaler, open(scaler_file, "wb"))
            logging.info("Sensor scaler fitted and saved")
        else:
            scaler = pickle.load(open(scaler_file, "rb"))
            df[numeric_cols] = scaler.transform(df[numeric_cols])
            logging.info("Sensor scaler loaded and applied")

        return df
    except Exception as e:
        raise PreprocessingError(f"Scaling failed: {e}")


# ----------------------------
# Save Processed Data
# ----------------------------
def save_processed_data(df: pd.DataFrame, output_path: str):
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logging.info(f"Processed sensor data saved to {output_path}")
    except Exception as e:
        raise PreprocessingError(f"Saving processed data failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        INPUT_PATH = "data/sensor_raw.csv"
        OUTPUT_PATH = "data/sensor_processed.csv"
        ARTIFACT_PATH = "artifacts"

        REQUIRED_COLS = ["timestamp", "temperature", "vibration", "pressure"]
        NUMERIC_COLS = ["temperature", "vibration", "pressure"]

        df = load_sensor_data(INPUT_PATH)
        validate_sensor_schema(df, REQUIRED_COLS)
        df = handle_missing_values(df)
        df = treat_outliers(df, NUMERIC_COLS)
        df = create_time_features(df, "timestamp")
        df = scale_features(df, NUMERIC_COLS, ARTIFACT_PATH, training=True)
        save_processed_data(df, OUTPUT_PATH)

        logging.info("Sensor preprocessing pipeline completed successfully")

    except PreprocessingError as e:
        logging.error(f"SENSOR PREPROCESSING FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
