"""The commands, from training to scores, on the demo data."""
import numpy as np
import pandas as pd
import pytest

from cats import MODELS, paths
from cats.benchmarks import get
from cats.cli import main


def test_windows_do_not_overlap(demo):
    b = get("gift_eval")
    cfg = "electricity/W/short"
    H = b.task(cfg).horizon
    o = {s: {(w.item_id): w.origin for w in b.windows(cfg, s) if w.window == 0} for s in ("extra", "training", "validation", "test")}
    for item, first in o["test"].items():
        assert [first - o[s][item] for s in ("validation", "training", "extra")] == [H, 2 * H, 3 * H]


@pytest.mark.parametrize("benchmark", ["gift_eval", "fev_bench"])
def test_train_and_evaluate(demo, benchmark, capsys):
    main(["train", "--on", benchmark])
    main(["evaluate", "--on", benchmark, "--selector", f"cats_{benchmark}", "--baselines", "--significance"])
    assert "lower error" in capsys.readouterr().out
    t = pd.read_csv(paths.results() / "evaluation" / f"{benchmark}_summary.csv", index_col=0)
    assert t.mase.idxmin() == "Oracle" and 1 <= t.models_per_window[f"cats_{benchmark}"] <= 4 and np.isfinite(t.mase).all()


def test_synthetic_training_and_predict(demo, tmp_path):
    main(["train", "--on", "synthetic", "--n", "200", "--name", "syn_test"])
    x = pd.DataFrame(dict(item_id=np.repeat(["a", "b"], 100), target=np.random.default_rng(0).normal(size=200)))
    x.to_csv(tmp_path / "x.csv", index=False)
    args = ["predict", "--selector", "syn_test", "--input", str(tmp_path / "x.csv"), "--horizon", "3", "--freq", "D"]
    main(args + ["--output", str(tmp_path / "choice.csv")])
    c = pd.read_csv(tmp_path / "choice.csv")
    np.testing.assert_allclose(c[[f"w_{m}" for m in MODELS]].sum(1), 1)
    for k, m in enumerate(MODELS):
        f = pd.DataFrame([dict(item_id=i, step=s, **{f"q{q / 10}": k for q in range(1, 10)}) for i in "ab" for s in (1, 2, 3)])
        f.to_csv(tmp_path / f"{m}.csv", index=False)
    main(args + ["--forecasts", str(tmp_path), "--output", str(tmp_path / "blend.csv")])
    want = (c[[f"w_{m}" for m in MODELS]].to_numpy() * np.arange(4)).sum(1)
    np.testing.assert_allclose(pd.read_csv(tmp_path / "blend.csv").groupby("item_id")["q0.5"].mean(), want)


def test_missing_data_gives_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setenv("CATS_HOME", str(tmp_path))
    with pytest.raises(SystemExit, match="cats generate"):
        main(["train", "--on", "synthetic"])
    with pytest.raises(SystemExit, match="cats forecast"):
        main(["evaluate", "--on", "gift_eval"])
