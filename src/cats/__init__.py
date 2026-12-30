"""CATS: a cost-aware time-series selector over a pool of forecasting foundation models."""
import os as _os

# Every step of the paper is measured on one CPU core. Set these variables before importing cats to use more.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "0.1.0"

MODELS = ["chronos2", "patchtst_fm", "sundial", "flowstate"]
MODEL_LABELS = {"chronos2": "Chronos-2", "patchtst_fm": "PatchTST-FM", "sundial": "Sundial", "flowstate": "FlowState"}
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SPLITS = ["extra", "training", "validation", "test"]

__all__ = ["MODELS", "MODEL_LABELS", "LEVELS", "SPLITS", "__version__"]
