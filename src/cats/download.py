"""Download the benchmark data to data/."""
import logging
import urllib.request

from cats import paths

log = logging.getLogger("cats")
TASKS = "https://raw.githubusercontent.com/autogluon/fev/main/benchmarks/fev_bench/tasks.yaml"


def gift_eval():
    """The GIFT-Eval datasets (huggingface.co/datasets/Salesforce/GiftEval), one folder per dataset."""
    from huggingface_hub import snapshot_download
    out = paths.data() / "gift_eval"
    snapshot_download("Salesforce/GiftEval", repo_type="dataset", local_dir=out)
    return out


def fev_bench(configs=None):
    """The datasets of fev-bench (huggingface.co/datasets/autogluon/fev_datasets) and its list of 100 tasks."""
    import shutil
    from pathlib import Path

    import yaml
    from huggingface_hub import hf_hub_download, snapshot_download
    out = paths.data() / "fev_bench"
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(TASKS) as r:
        text = r.read().decode("utf-8")
    names = {t["dataset_config"] for t in yaml.safe_load(text)["tasks"]}
    names = sorted(names & set(configs) if configs else names)
    card = Path(hf_hub_download("autogluon/fev_datasets", "README.md", repo_type="dataset")).read_text(encoding="utf-8")
    pattern = {c["config_name"]: c["data_files"][0]["path"] for c in yaml.safe_load(card.split("---")[1])["configs"]}
    cache = Path(snapshot_download("autogluon/fev_datasets", repo_type="dataset", allow_patterns=[pattern[n] for n in names]))
    for n in names:
        (out / n).mkdir(exist_ok=True)
        for f in sorted(cache.glob(pattern[n])):
            shutil.copyfile(f, out / n / f.name)
    (out / "tasks.yaml").write_text(text, encoding="utf-8")
    log.info("%d datasets in %s", len(names), out)
    return out


SOURCES = {"gift_eval": gift_eval, "fev_bench": fev_bench}
