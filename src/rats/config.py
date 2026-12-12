"""YAML config loader."""
import os, yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def load_config(path=None):
    path = path or os.path.join(ROOT, "configs", "default.yaml")
    with open(path) as f:
        return yaml.safe_load(f)

def load_scenarios(path=None):
    path = path or os.path.join(ROOT, "configs", "scenarios.yaml")
    with open(path) as f:
        return yaml.safe_load(f)
