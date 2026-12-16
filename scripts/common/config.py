"""Load and merge TOML experiment configurations."""

import copy
import os
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path):
    return expand(tomllib.loads(Path(path).read_text()))


def expand(value):
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    return value


def method_config(config, method, draft=None):
    selected = config['methods'][method]
    result = merge(config, {k: v for k, v in selected.items() if k != 'description'})
    result.pop('methods', None)
    result['method'] = method
    if draft is not None:
        result['server']['speculative_draft_model_path'] = str(Path(draft).expanduser().resolve())
    return result
