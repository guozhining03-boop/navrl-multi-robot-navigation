"""Load project parameters from config/params.yaml."""
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config", "params.yaml")


def load_params():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


PARAMS = load_params()
