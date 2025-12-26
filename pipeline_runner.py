import logging

from config_loader_sensor import load_sensor_config

import data_ingestion_sensor
import data_preprocessing_sensor
import data_feature_engineering_sensor
import data_model_training_sensor
import data_model_evaluation_sensor

import os
import logging

def setup_logging():
    log_file = "logs/pipeline.log"
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True   # 
    )



logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main():
    setup_logging() 
    logging.info("Starting SENSOR ML pipeline")

    config = load_sensor_config("params_sensor.yaml")

    data_ingestion_sensor.main("params_sensor.yaml")
    data_preprocessing_sensor.main()
    data_feature_engineering_sensor.main()
    data_model_training_sensor.main()
    data_model_evaluation_sensor.main()


    logging.info("SENSOR ML pipeline completed successfully")


if __name__ == "__main__":
    main()
