import os
import logging
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class ModelTrainingError(Exception):
    pass


# ----------------------------
# Load Feature Engineered Data
# ----------------------------
def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded sensor feature data: {df.shape}")
        return df
    except Exception as e:
        raise ModelTrainingError(f"Failed to load data: {e}")


# ----------------------------
# Validate Time Series Schema
# ----------------------------
def validate_schema(df: pd.DataFrame, timestamp_col: str):
    try:
        if timestamp_col not in df.columns:
            raise ValueError("Timestamp column missing")

        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        if not df[timestamp_col].is_monotonic_increasing:
            raise ValueError("Timestamps are not ordered")

        logging.info("Time-series schema validated")
    except Exception as e:
        raise ModelTrainingError(f"Schema validation failed: {e}")


# ----------------------------
# Generate Target (Next-Step Prediction)
# ----------------------------
def generate_target(df: pd.DataFrame, target_col: str):
    try:
        df = df.copy()
        df["target"] = df[target_col].shift(-1)
        df = df.dropna()
        logging.info("Target generated using forward shift")
        return df
    except Exception as e:
        raise ModelTrainingError(f"Target generation failed: {e}")


# ----------------------------
# Time-Based Train / Validation Split
# ----------------------------
def time_split(df: pd.DataFrame, split_ratio=0.8):
    try:
        split_idx = int(len(df) * split_ratio)
        train_df = df.iloc[:split_idx]
        val_df = df.iloc[split_idx:]
        logging.info("Time-based split applied")
        return train_df, val_df
    except Exception as e:
        raise ModelTrainingError(f"Time split failed: {e}")


# ----------------------------
# Model Factory
# ----------------------------
def get_model():
    try:
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
        return model
    except Exception as e:
        raise ModelTrainingError(f"Model initialization failed: {e}")


# ----------------------------
# Train Model
# ----------------------------
def train_model(model, X_train, y_train):
    try:
        model.fit(X_train, y_train)
        logging.info("Sensor model trained successfully")
        return model
    except Exception as e:
        raise ModelTrainingError(f"Training failed: {e}")


# ----------------------------
# Evaluate Model
# ----------------------------
def evaluate_model(model, X_val, y_val):
    try:
        preds = model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        logging.info(f"Validation MAE={mae:.4f}, RMSE={rmse:.4f}")
        return {"MAE": mae, "RMSE": rmse}
    except Exception as e:
        raise ModelTrainingError(f"Evaluation failed: {e}")


# ----------------------------
# Save Model
# ----------------------------
def save_model(model, artifact_path: str):
    try:
        os.makedirs(artifact_path, exist_ok=True)
        path = os.path.join(artifact_path, "sensor_model.pkl")
        pickle.dump(model, open(path, "wb"))
        logging.info("Sensor model saved")
    except Exception as e:
        raise ModelTrainingError(f"Saving model failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        INPUT_PATH = "data/sensor_features.csv"
        ARTIFACT_PATH = "artifacts"
        TIMESTAMP_COL = "timestamp"
        TARGET_SOURCE_COL = "temperature"

        df = load_data(INPUT_PATH)
        validate_schema(df, TIMESTAMP_COL)

        df = generate_target(df, TARGET_SOURCE_COL)

        # 🔑 Time split BEFORE dropping timestamp
        train_df, val_df = time_split(df)

        X_train = train_df.drop(columns=["target", TIMESTAMP_COL])
        y_train = train_df["target"]

        X_val = val_df.drop(columns=["target", TIMESTAMP_COL])
        y_val = val_df["target"]

        model = get_model()
        model = train_model(model, X_train, y_train)
        evaluate_model(model, X_val, y_val)
        save_model(model, ARTIFACT_PATH)

        logging.info("Sensor model training completed successfully")

    except ModelTrainingError as e:
        logging.error(f"SENSOR MODEL TRAINING FAILED: {e}")
        raise



if __name__ == "__main__":
    main()
