import os
import yaml
from pathlib import Path


def get_config(config_path: str = None):
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config.yaml"

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    os.makedirs(config['output']['model_save_path'], exist_ok=True)
    os.makedirs(config['output']['results_path'], exist_ok=True)
    os.makedirs(config['output']['logs_path'], exist_ok=True)
    os.makedirs(config['data']['raw_root'], exist_ok=True)
    os.makedirs(config['data']['processed_root'], exist_ok=True)

    return config
