"""Read the files of configs/ (the settings used in the paper)."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from cats import MODELS, paths


@lru_cache(maxsize=None)
def _read(name, folder):
    return json.loads((paths.configs() / f"{name}.json").read_text(encoding="utf-8"))


def load(name: str) -> dict:
    """One settings file, e.g. load("cats_gift_eval")."""
    return json.loads(json.dumps(_read(name, str(paths.configs()))))


def characteristic_names() -> list:
    """The 38 characteristics kept by the elimination."""
    return load("cats_gift_eval")["characteristics"]


def categories() -> dict:
    """Levels of the categorical characteristics, in the order the selector uses."""
    return load("categories")


def model_ms(benchmark: str = "gift_eval") -> np.ndarray:
    """Mean time (ms) of one forecast window for each candidate model, in the order of cats.MODELS."""
    t = load("model_times")[benchmark]
    return np.array([t[m] for m in MODELS])


def characteristic_costs() -> pd.DataFrame:
    """The 885 candidate characteristics with their timing group, shared step and measured cost."""
    return pd.read_csv(paths.configs() / "characteristics_885.csv", keep_default_na=False)
