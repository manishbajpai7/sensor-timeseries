import os
import yaml
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class IngestionError(Exception):
    pass


def load_config(config_path: str):
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise IngestionError(f"Config load failed: {e}")


def fetch_sensor_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Sensor data loaded: {len(df)} rows")
        return df
    except Exception as e:
        raise IngestionError(f"Sensor data fetch failed: {e}")


def validate_sensor_schema(df: pd.DataFrame, required_cols: list):
    try:
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        logging.info("Sensor schema validation passed")
    except Exception as e:
        raise IngestionError(f"Schema validation failed: {e}")


def sensor_quality_checks(df: pd.DataFrame):
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if df.isnull().any().any():
            logging.warning("Null values detected in sensor data")
        return df
    except Exception as e:
        raise IngestionError(f"Quality checks failed: {e}")


def transform_sensor_data(df: pd.DataFrame):
    try:
        df = df.sort_values("timestamp")
        df.columns = df.columns.str.lower()
        return df
    except Exception as e:
        raise IngestionError(f"Transformation failed: {e}")


def write_data(df: pd.DataFrame, output_path: str):
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logging.info(f"Sensor data written to {output_path}")
    except Exception as e:
        raise IngestionError(f"Write failed: {e}")


def main(config_path="params_sensor.yaml"):
    try:
        config = load_config(config_path)

        raw_path = config["paths"]["raw_data"]
        required_cols = ["timestamp", "temperature", "vibration", "pressure"]

        df = fetch_sensor_data(raw_path)
        validate_sensor_schema(df, required_cols)
        df = sensor_quality_checks(df)
        df = transform_sensor_data(df)

        write_data(df, raw_path)

        logging.info("Sensor ingestion completed successfully")

    except IngestionError as e:
        logging.error(f"SENSOR INGESTION FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
