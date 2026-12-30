"""Where files live. Everything is under one home folder: the CATS_HOME variable, else the current folder.

    data/gift_eval/                 the GIFT-Eval download
    data/fev_bench/                 the fev-bench download, with tasks.yaml
    data/synthetic/<set>/           generated series
    data/characteristics/...        characteristics of the windows
    forecasts/<benchmark>/...       stored forecasts of the foundation models
    results/                        trained selectors, tables and figures
"""
import os
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("CATS_HOME", ".")).expanduser().resolve()


def is_demo() -> bool:
    """True in a folder made by `cats demo` (small artificial data)."""
    return (home() / "DEMO").exists()


def data() -> Path:
    return home() / "data"


def forecasts() -> Path:
    return home() / "forecasts"


def results() -> Path:
    return home() / "results"


def characteristics(benchmark: str, split: str, full: bool = False) -> Path:
    return data() / ("characteristics_all" if full else "characteristics") / benchmark / split


def configs() -> Path:
    """The paper settings: CATS_CONFIGS, else the copy inside the package, else the configs/ folder of the clone."""
    if os.environ.get("CATS_CONFIGS"):
        return Path(os.environ["CATS_CONFIGS"])
    packaged = Path(__file__).parent / "configs"
    return packaged if packaged.exists() else Path(__file__).resolve().parents[2] / "configs"


def key(name: str) -> str:
    """File name of a configuration or task."""
    return name.replace("/", "__")


def write_parquet(df, path) -> None:
    """Write next to the target, then rename, so that an interrupted run never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
