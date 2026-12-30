"""The selector: XGBoost gives one probability per foundation model, the confidence rule decides what to run."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cats import MODELS, settings
from cats.characteristics.compute import design_matrix
from cats.selector import rule


def fit_xgboost(X, y, params, rounds, X_stop=None, y_stop=None, patience=50):
    """Multi-class XGBoost on one CPU core, seed 0. With X_stop, the number of rounds is chosen by early stopping."""
    import xgboost as xgb
    kw = dict(objective="multi:softprob", tree_method="hist", enable_categorical=True, nthread=1, n_jobs=1, random_state=0,
              n_estimators=int(rounds), **params)
    if X_stop is not None:
        kw["early_stopping_rounds"] = patience
    model, y, weight = xgb.XGBClassifier(**kw), np.asarray(y), None
    absent = sorted(set(range(len(MODELS))) - set(np.unique(y).tolist()))
    if absent:      # small data: a model that never wins still needs its class, so add one row with almost no weight
        X = pd.concat([X, X.iloc[[0] * len(absent)]], ignore_index=True)
        y, weight = np.concatenate([y, absent]), np.concatenate([np.ones(len(y)), np.full(len(absent), 1e-6)])
    model.fit(X, y, sample_weight=weight, eval_set=None if X_stop is None else [(X_stop, y_stop)], verbose=False)
    return model


def predict(model, X, chunk=40000):
    out = [model.predict_proba(X.iloc[i:i + chunk]) for i in range(0, len(X), chunk)]
    return np.concatenate(out) if out else np.zeros((0, len(MODELS)))


class Selector:
    """A trained selector with everything needed to use it: characteristics, thresholds and settings.

        selector = Selector.load("results/selectors/cats_gift_eval")
        P = selector.probabilities(characteristics)      # one row per window, one column per model
        W = selector.weights(P)                          # weights of the forecasts, 0 = the model does not run
    """

    def __init__(self, characteristics, params, rounds, T=None, c=None, models=MODELS, categories=None, name="selector", info=None):
        self.characteristics, self.params, self.rounds = list(characteristics), dict(params), int(rounds)
        self.T, self.c, self.models, self.name = T, c, list(models), name
        self.categories = categories or settings.categories()
        self.info = info or {}
        self.model = None

    @classmethod
    def from_settings(cls, name):
        """An untrained selector with the settings of configs/<name>.json."""
        s = settings.load(name)
        return cls(s["characteristics"], s["params"], s["rounds"], s["T"], s["c"], name=name)

    def inputs(self, df):
        return design_matrix(df, self.characteristics, self.categories)

    def fit(self, df, y):
        self.model = fit_xgboost(self.inputs(df), np.asarray(y), self.params, self.rounds)
        return self

    def fit_early_stopping(self, df, y, df_stop, y_stop, max_rounds=2000, patience=50):
        """As on fev-bench: the number of rounds is chosen on the validation windows."""
        self.model = fit_xgboost(self.inputs(df), np.asarray(y), self.params, max_rounds, self.inputs(df_stop), np.asarray(y_stop), patience)
        self.rounds = int(self.model.best_iteration + 1)
        return self

    def probabilities(self, df):
        return predict(self.model, self.inputs(df))

    def weights(self, P, finite=None):
        return rule.weights(P, self.T, self.c, finite)

    def models_to_run(self, P):
        return rule.models_to_run(P, self.T, self.c)

    def decide(self, df):
        """Table with the probabilities, the models to run and their weights, one row per window."""
        P = self.probabilities(df)
        W, R = self.weights(P), self.models_to_run(P)
        out = {f"p_{m}": P[:, i] for i, m in enumerate(self.models)}
        out["run"] = [",".join(m for m, r in zip(self.models, row) if r) for row in R]
        out |= {f"w_{m}": W[:, i] for i, m in enumerate(self.models)}
        return pd.DataFrame(out)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_model(folder / "model.json")
        d = dict(name=self.name, models=self.models, characteristics=self.characteristics, categories=self.categories, params=self.params,
                 rounds=self.rounds, T=self.T, c=self.c, info=self.info)
        (folder / "selector.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
        return folder

    @classmethod
    def load(cls, folder):
        import xgboost as xgb
        folder = Path(folder)
        d = json.loads((folder / "selector.json").read_text(encoding="utf-8"))
        s = cls(d["characteristics"], d["params"], d["rounds"], d["T"], d["c"], d["models"], d["categories"], d["name"], d["info"])
        s.model = xgb.XGBClassifier()
        s.model.load_model(folder / "model.json")
        return s
