# Running the foundation models

`cats forecast` runs one model at a time on a CUDA GPU. The four models need different versions of their libraries, so give each one its own Python environment. The rest of CATS does not need a GPU.

| `--model` | Checkpoint | Code |
|---|---|---|
| `chronos2` | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) | `chronos-forecasting` (PyPI) |
| `patchtst_fm` | [ibm-research/patchtst-fm-r1](https://huggingface.co/ibm-research/patchtst-fm-r1) | branch `patchtst-fm-gift` of [granite-tsfm](https://github.com/ibm-granite/granite-tsfm) |
| `sundial` | [thuml/sundial-base-128m](https://huggingface.co/thuml/sundial-base-128m) | `transformers==4.40.1` |
| `flowstate` | [ibm-research/flowstate](https://huggingface.co/ibm-research/flowstate), revision `r1.1` | branch `gift-flowstate` of granite-tsfm |

## Environments

In each environment, install a CUDA build of PyTorch first, then the model, then this package without its dependencies (they are only needed to train the selector).

```bash
# Chronos-2
python -m venv envs/chronos2 && source envs/chronos2/bin/activate
pip install torch "chronos-forecasting>=2.0" gluonts "pandas<3" pyarrow pyyaml scipy
pip install --no-deps -e .

# PatchTST-FM
git clone -b patchtst-fm-gift https://github.com/ibm-granite/granite-tsfm external_repos/granite-tsfm-patchtst
python -m venv envs/patchtst_fm && source envs/patchtst_fm/bin/activate
pip install torch gluonts "pandas<3" pyarrow pyyaml scipy tqdm -e external_repos/granite-tsfm-patchtst
pip install --no-deps -e .
export GRANITE_TSFM_SRC=$PWD/external_repos/granite-tsfm-patchtst

# Sundial
python -m venv envs/sundial && source envs/sundial/bin/activate
pip install torch "transformers==4.40.1" gluonts "pandas<3" pyarrow pyyaml scipy
pip install --no-deps -e .

# FlowState
git clone -b gift-flowstate https://github.com/ibm-granite/granite-tsfm external_repos/granite-tsfm-flowstate
python -m venv envs/flowstate && source envs/flowstate/bin/activate
pip install torch gluonts "pandas<3" pyarrow pyyaml scipy -e external_repos/granite-tsfm-flowstate
pip install --no-deps -e .
export FLOWSTATE_SRC=$PWD/external_repos/granite-tsfm-flowstate
```

## Protocol of the paper

- Each model follows its own GIFT-Eval notebook. Windows are forecast one at a time, and the time of each one is measured.
- Multivariate items are treated as separate series, except for Chronos-2 on GIFT-Eval, which receives the variates of an item together, as in its notebook. Covariates are ignored.
- fev-bench has no notebook for these models. PatchTST-FM reads its frequency from a GIFT-Eval dataset of the same frequency, and FlowState receives the frequency of the task and the closest domain.

## Files

`forecasts/<benchmark>/<split>/<model>/<configuration>.parquet`, one row per window:

| Column | Meaning |
|---|---|
| `item_id`, `variate`, `window`, `origin` | the window; `origin` is the number of known values before it |
| `q` | the forecast: 9 quantile levels (0.1 to 0.9) times the horizon, level by level |
| `mase`, `n_obs`, `scale` | error of the median, number of observed values, seasonal error of the history |
| `inference_ms` | time of the model on this window |

To use forecasts that you already have, or another version of a model, write files with these columns.
