# Balancing Accuracy and Efficiency in Time Series Foundation Model Selection

Code of **CATS** (Cost-Aware Time-series Selector). CATS looks at the characteristics of a series and decides which foundation models to run **before running any of them**: one model when it is confident, a small weighted blend otherwise.

<p align="center"><img src="docs/method.png" alt="The six steps of CATS: input window, characteristics, selector, confidence rule, run the chosen models, weighted forecast" width="720"></p>

| | GIFT-Eval MASE | GIFT-Eval CRPS | Model runs | fev-bench MASE | fev-bench CRPS | Model runs |
|---|---|---|---|---|---|---|
| Best single model on each metric | 0.7015 | 0.4830 | 1 | 0.6592 | 0.5127 | 1 |
| TimeRouter | 0.6770 | 0.4720 | 4 + 4 | 0.6391 | 0.4984 | 4 + 4 |
| CATS-Syn (trained on synthetic series only) | 0.6840 | **0.4667** | 2.48 | 0.6476 | 0.4989 | 2.86 |
| **CATS** | **0.6752** | **0.4667** | **2.32** | **0.6216** | **0.4872** | **2.94** |

MASE and CRPS are relative to seasonal naive (lower is better). Model runs are per test window; TimeRouter also runs its four models on the window before. The candidates are Chronos-2, PatchTST-FM, Sundial and FlowState. The full comparison is Table 1 of the paper.

**Contents:** [Install](#install) · [Try it in two minutes](#try-it-in-two-minutes) · [Commands](#commands) · [Full run](#full-run-from-the-data-to-the-scores) · [Use it on your own series](#use-it-on-your-own-series) · [Reproduce the paper](#reproduce-the-paper) · [Python](#use-it-from-python) · [Contributors](#contributors) · [Citation](#citation)

## Install

Python 3.10 to 3.12, tested with 3.12 (one of the dependencies, `tsfeatures`, does not install on 3.13).

```bash
git clone https://github.com/bilelBenziane/cats-forecasting
cd cats-forecasting
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[experiments,dev]"
cats --help
```

Only `cats forecast` needs a GPU, and one environment per foundation model: see [docs/foundation_models.md](docs/foundation_models.md).

## Try it in two minutes

`cats demo` writes a small artificial example: random series, and four simple methods in place of the foundation models. No GPU and no download. The scores mean nothing, but every command and notebook runs on it.

```bash
cats demo --home cats-demo
cats train --on gift_eval --home cats-demo
cats train --on synthetic --n 200 --home cats-demo
cats evaluate --on gift_eval --selector cats_gift_eval cats_syn --baselines --home cats-demo
```

## Commands

Every command reads and writes in one home folder, with `data/`, `forecasts/` and `results/` inside. It is the current folder by default. Change it with `--home <folder>` or with the variable `CATS_HOME`. Files that already exist are skipped, so a stopped command can be started again. `cats <command> --help` lists all the options.

| Command | What it does |
|---|---|
| `cats download` | downloads the data of a benchmark |
| `cats generate` | generates synthetic series |
| `cats forecast` | runs a foundation model and stores its forecasts (GPU) |
| `cats characterize` | computes the characteristics of the windows |
| `cats train` | trains a selector and chooses its thresholds |
| `cats predict` | chooses the models for your own series |
| `cats evaluate` | scores selectors and baselines on the test windows |
| `cats demo` | builds the small artificial example |

### `cats download`

```bash
cats download --data gift_eval
cats download --data fev_bench
```

### `cats generate`

```bash
cats generate --n 30000                      # random parameters, used by CATS-Syn
cats generate --kind matched --n 1000        # series that imitate GIFT-Eval windows (ablation 5.3.8)
```

| Option | Meaning |
|---|---|
| `--n` | number of series (default 30000) |
| `--start` | number of the first series; series *i* is always the same, whatever `--n` |
| `--kind` | `generic` (default) or `matched` (needs the characteristics of the GIFT-Eval validation windows) |
| `--evaluations` | search effort for each matched series (default 300) |

### `cats forecast`

```bash
cats forecast --model chronos2 --data gift_eval --split training validation test
cats forecast --model sundial --data synthetic
cats forecast --model all --data gift_eval --configs m4_hourly/H/short --stand-in     # try it without a GPU
```

| Option | Meaning |
|---|---|
| `--model` | `chronos2`, `patchtst_fm`, `sundial`, `flowstate` or `all` |
| `--data` | `gift_eval`, `fev_bench`, `synthetic` or `synthetic_matched` |
| `--split` | `training`, `validation`, `test` (default: these three) and `extra`, a third past window used by the FairAMO baseline only |
| `--configs` | only these GIFT-Eval configurations or fev-bench tasks |
| `--stand-in` | a simple method instead of the model |
| `--overwrite` | compute again what is already stored |

### `cats characterize`

```bash
cats characterize --data gift_eval
cats characterize --data gift_eval --all     # all candidate characteristics, for --eliminate
```

| Option | Meaning |
|---|---|
| `--data` | `gift_eval` or `fev_bench` (synthetic series get theirs when they are generated) |
| `--split`, `--configs`, `--overwrite` | as above |
| `--all` | every candidate characteristic (about 150 ms per window) instead of the 38 of the paper (0.5 ms) |

### `cats train`

```bash
cats train --on gift_eval                    # CATS, with the settings of the paper
cats train --on synthetic --n 30000          # CATS-Syn
cats train --on gift_eval --tune --trials 100 --name my_selector
```

| Option | Meaning |
|---|---|
| `--on` | `gift_eval`, `fev_bench` (their training and validation windows) or `synthetic` |
| `--n`, `--start`, `--kind` | which synthetic series to use |
| `--tune` | search the XGBoost settings again with Optuna; `--trials` and `--max-rounds` set the effort |
| `--eliminate` | start from the 885 characteristics and run the cost-aware elimination |
| `--configs` | only these configurations or tasks |
| `--name` | name of the selector (default `cats_gift_eval`, `cats_fev_bench` or `cats_syn`) |

The selector is saved in `results/selectors/<name>`. The thresholds *T* and *c* are always chosen on validation windows, never on test windows.

### `cats predict`

```bash
cats predict --selector cats_syn --input my_series.csv --horizon 24 --freq H --output choice.csv
```

| Option | Meaning |
|---|---|
| `--selector` | a name in `results/selectors`, or a folder |
| `--input` | csv or parquet file with the columns `item_id`, `target` and, if you have it, `timestamp` |
| `--horizon`, `--freq` | steps to forecast, and frequency: `5T`, `15T`, `H`, `D`, `W-SUN`, `M`, `Q-DEC`, `A-DEC` |
| `--domain` | optional: `Econ/Fin`, `Energy`, `Healthcare`, `Nature`, `Sales`, `Transport` or `Web/CloudOps` |
| `--forecasts` | folder with the forecasts of the chosen models: also returns their blend |
| `--output` | csv or parquet file (default: print) |

### `cats evaluate`

```bash
cats evaluate --on gift_eval --selector cats_gift_eval cats_syn --baselines --timerouter --significance
```

| Option | Meaning |
|---|---|
| `--on` | `gift_eval` or `fev_bench` |
| `--selector` | one or more selectors |
| `--baselines` | also equal average, median, oracle, FairAMO and TSOrchestra (needs the forecasts of the past windows) |
| `--timerouter` | with `--baselines`, also the released router of TimeRouter (downloaded, about 170 MB) |
| `--significance` | print the paired bootstrap of the first selector against the others |

It prints MASE, CRPS, model runs and times, and saves them in `results/evaluation`.

## Full run, from the data to the scores

```bash
# 1. data
cats download --data gift_eval
cats generate --n 30000

# 2. forecasts: repeat for patchtst_fm, sundial and flowstate, each in its own environment (GPU)
cats forecast --model chronos2 --data gift_eval --split extra training validation test
cats forecast --model chronos2 --data synthetic

# 3. characteristics
cats characterize --data gift_eval

# 4. selectors
cats train --on gift_eval
cats train --on synthetic

# 5. scores
cats evaluate --on gift_eval --selector cats_gift_eval cats_syn --baselines --timerouter
```

On one GPU, the forecasts of the past windows of GIFT-Eval take about 23 hours for the four models, and those of the 30,000 synthetic series about 1.6 hours. Training CATS with the settings of the paper takes minutes on one CPU core.

## Use it on your own series

1. Put the series in a file with the columns `item_id`, `timestamp` and `target`.
2. Ask the selector which models to run. CATS-Syn needs no data of yours for training.

   ```bash
   cats predict --selector cats_syn --input my_series.csv --horizon 24 --freq H --output choice.csv
   ```

   `choice.csv` has one row per series: the probability of each model (`p_`), the models to run (`run`) and their weights (`w_`).
3. Run these models on these series, with your own code. Save one file per model, `my_forecasts/<model>.parquet` or `.csv`, with the columns `item_id`, `step` and `q0.1` to `q0.9`.
4. Blend them:

   ```bash
   cats predict --selector cats_syn --input my_series.csv --horizon 24 --freq H --forecasts my_forecasts --output forecast.csv
   ```

## Reproduce the paper

One notebook per table or ablation, in `experiments/`. Each one says which files it needs, and shows the values of the paper next to the new ones. Start them from the root of the repository with `jupyter lab`, or set `CATS_HOME` to your home folder.

| Notebook | Paper |
|---|---|
| [`01_table1_forecasting_effectiveness`](experiments/01_table1_forecasting_effectiveness.ipynb) | Table 1, accuracy on both benchmarks and significance |
| [`02_table2_inference_time`](experiments/02_table2_inference_time.ipynb) | Table 2, time per test window |
| [`03_table3_training_cost`](experiments/03_table3_training_cost.ipynb) | Table 3, what each method needs before its first forecast |
| [`04_ablation_confidence_rule`](experiments/04_ablation_confidence_rule.ipynb) | 5.3.1, Table 4 |
| [`05_ablation_number_of_characteristics`](experiments/05_ablation_number_of_characteristics.ipynb) | 5.3.2, Table 5 and Figure 2 |
| [`06_ablation_confidence_reliability`](experiments/06_ablation_confidence_reliability.ipynb) | 5.3.3, Table 6 and Figure 3 |
| [`07_ablation_cheaper_thresholds`](experiments/07_ablation_cheaper_thresholds.ipynb) | 5.3.4, Table 7 and Figure 4 |
| [`08_ablation_learned_gate`](experiments/08_ablation_learned_gate.ipynb) | 5.3.5, Table 8 and Figure 5 |
| [`09_ablation_number_of_synthetic_series`](experiments/09_ablation_number_of_synthetic_series.ipynb) | 5.3.6, Figure 6 |
| [`10_ablation_extra_training_data`](experiments/10_ablation_extra_training_data.ipynb) | 5.3.7, Table 9 |
| [`11_ablation_matched_or_generic`](experiments/11_ablation_matched_or_generic.ipynb) | 5.3.8, Figure 7 |

The settings of the paper are in `configs/`: the 38 characteristics, the XGBoost settings, *T* and *c* of each selector, and the 885 candidate characteristics with their measured cost. The version of XGBoost, the library versions and the GPU can change the last digits.

Some characteristics of `tsfresh` are computed after `tsfeatures.intervals`, which changes the array it receives. The extractor keeps this order on purpose, because all the results of the paper were computed this way.

## Use it from Python

```python
from cats.predict import choose
from cats.selector import Selector

selector = Selector.load("results/selectors/cats_syn")
choice = choose(selector, {"store_1": values}, horizon=28, freq="D")   # values: the history, a numpy array
print(choice.run[0])                                                    # e.g. chronos2,flowstate
```

## Layout

```
src/cats/
  synthetic/         generator of the synthetic series
  characteristics/   extraction, and cost-aware elimination
  selector/          XGBoost selector, confidence rule, tuning, training, learned gate
  forecasters/       runners of the four foundation models
  baselines/         averages, oracle, FairAMO, TSOrchestra, TimeRouter
  benchmarks/        GIFT-Eval, fev-bench and the synthetic series
  evaluation/        MASE, CRPS, tables, paired bootstrap
  experiments/       code of the notebooks
experiments/         one notebook per table or ablation
configs/             settings of the paper
tests/               unit tests
data/ forecasts/ results/   your files (ignored by git)
```

## Tests

```bash
pytest -m "not slow"     # unit tests
pytest                   # also runs the 11 notebooks on the demo data
```

## Contributors

- [Bilel Abderrahmane Benziane](https://github.com/bilelBenziane), bilel.benziane2016@gmail.com
- [Xavier Schepler](https://github.com/xavierXV3), xavier.schepler@gmail.com

## Citation

If you use our work, please cite our paper. The arXiv link and the BibTeX entry will be added here as soon as the preprint is online.

## License

MIT, see [LICENSE](LICENSE). `src/cats/baselines/timerouter_vendor` holds two unmodified files of [TimeRouter](https://github.com/UConn-DSIS/TimeRouter) (MIT). The Sundial runner is adapted from the [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) notebook (Apache-2.0). The foundation models and the datasets have their own licenses.
