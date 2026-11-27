import os
import sys
import yaml
from pathlib import Path
from typing import Optional, Dict, Any

def _find_config_file(config_path: Optional[Path] = None) -> Path:

    if config_path is not None:
        config_path = Path(config_path)
        if config_path.exists():
            return config_path

    default_path = Path(__file__).parent.parent / "config.yaml"
    if default_path.exists():
        return default_path

    cwd_path = Path.cwd() / "config.yaml"
    if cwd_path.exists():
        return cwd_path

    parent_path = Path.cwd().parent / "config.yaml"
    if parent_path.exists():
        return parent_path

    raise FileNotFoundError(
        f"Configuration file 'config.yaml' not found.\n"
        f"Searched locations:\n"
        f"  - {default_path}\n"
        f"  - {cwd_path}\n"
        f"  - {parent_path}\n"
        f"  - (user specified: {config_path})"
    )

def _safe_get(config: Dict[str, Any], keys: list, default=None):

    for key in keys:
        if not isinstance(config, dict):
            return default
        if key not in config:
            raise KeyError(
                f"Missing required configuration key: '{key}'\n"
                f"Full path: {' -> '.join(keys)}\n"
                f"Available keys at this level: {list(config.keys()) if isinstance(config, dict) else 'not a dict'}"
            )
        config = config[key]
    return config

def get_config(config_path: Optional[Path] = None) -> Dict[str, Any]:

    try:
        config_path = _find_config_file(config_path)
    except FileNotFoundError as e:
        print(f"{e}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        print(
            f"YAML parsing error in {config_path}:\n"
            f"   {e}\n"
            f"   Please check the syntax of your config.yaml file.",
            file=sys.stderr
        )
        sys.exit(1)
    except Exception as e:
        print(f"Error reading config file {config_path}: {e}", file=sys.stderr)
        sys.exit(1)

    if config is None:
        print(f"Config file {config_path} is empty.", file=sys.stderr)
        sys.exit(1)

    try:

        output_paths = {
            'model_save_path': _safe_get(config, ['output', 'model_save_path']),
            'results_path': _safe_get(config, ['output', 'results_path']),
            'logs_path': _safe_get(config, ['output', 'logs_path']),
        }
        data_paths = {
            'raw_root': _safe_get(config, ['data', 'raw_root']),
            'processed_root': _safe_get(config, ['data', 'processed_root']),
        }

        for name, path in {**output_paths, **data_paths}.items():
            if path:
                try:
                    Path(path).mkdir(parents=True, exist_ok=True)
                except PermissionError as e:
                    print(
                        f"Permission denied while creating directory: {path}\n"
                        f"   {e}\n"
                        f"   Please check write permissions for this path.",
                        file=sys.stderr
                    )
                    sys.exit(1)
                except OSError as e:
                    print(
                        f"Failed to create directory: {path}\n"
                        f"   {e}",
                        file=sys.stderr
                    )
                    sys.exit(1)

    except KeyError as e:
        print(
            f"{e}\n"
            f"   Please ensure your config.yaml has the required structure.\n"
            f"   Required sections:\n"
            f"     - output.model_save_path\n"
            f"     - output.results_path\n"
            f"     - output.logs_path\n"
            f"     - data.raw_root\n"
            f"     - data.processed_root",
            file=sys.stderr
        )
        sys.exit(1)

    print(f"Config loaded from: {config_path}")

    return config
