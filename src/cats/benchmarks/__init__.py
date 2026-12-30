"""The benchmarks and the synthetic series, behind one interface."""
from cats.benchmarks.fev_bench import FevBench
from cats.benchmarks.gift_eval import GiftEval
from cats.benchmarks.synthetic import Synthetic


def get(name):
    """Benchmark by name: gift_eval, fev_bench, synthetic (generic series) or synthetic_matched."""
    makers = {"gift_eval": GiftEval, "fev_bench": FevBench, "synthetic": Synthetic, "synthetic_generic": Synthetic,
              "synthetic_matched": lambda: Synthetic("matched")}
    if name not in makers:
        raise ValueError(f"unknown benchmark {name}; choose from {sorted(makers)}")
    return makers[name]()


__all__ = ["FevBench", "GiftEval", "Synthetic", "get"]
