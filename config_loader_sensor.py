import yaml

class ConfigError(Exception):
    pass


def load_sensor_config(path: str) -> dict:
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise ConfigError(f"Failed to load sensor config: {e}")
