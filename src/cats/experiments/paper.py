"""Values printed in the paper, shown next to the new results in the notebooks (MASE and CRPS relative to seasonal naive)."""
import pandas as pd


def _t(columns, rows):
    return pd.DataFrame([r[1:] for r in rows], index=[r[0] for r in rows], columns=pd.MultiIndex.from_tuples(columns))


_G, _F = "GIFT-Eval", "fev-bench"
TABLE_1 = _t([(b, c) for b in (_G, _F) for c in ("Model runs", "MASE", "CRPS")], [
    ("Sundial", 1, .7496, .5598, 1, .7326, .6082), ("PatchTST-FM", 1, .7072, .4830, 1, .6592, .5127),
    ("Chronos-2", 1, .7032, .4937, 1, .6718, .5174), ("FlowState", 1, .7015, .4866, 1, .6831, .5233),
    ("Oracle", 1, .5987, .4271, 1, .5299, .4203), ("Equal average", 4, .6893, .4772, 4, .6527, .5047),
    ("Median", 4, .6863, .4706, 4, .6486, .5013), ("FairAMO", 1, .6856, .4929, 1, .6275, .4899),
    ("TSOrchestra", 4, .6813, .4787, 4, .6227, .4871), ("TimeRouter", 4, .6770, .4720, 4, .6391, .4984),
    ("CATS-Syn", 2.48, .6840, .4667, 2.86, .6476, .4989), ("CATS", 2.32, .6752, .4667, 2.94, .6216, .4872)])
TABLE_2 = _t([(b, c) for b in (_G, _F) for c in ("Characteristics", "Selection", "Inference", "Total")], [
    ("Sundial", 0, 0, 91.40, 91.40, 0, 0, 81.40, 81.40), ("PatchTST-FM", 0, 0, 22.23, 22.23, 0, 0, 19.62, 19.62),
    ("Chronos-2", 0, 0, 26.04, 26.04, 0, 0, 22.90, 22.90), ("FlowState", 0, 0, 36.65, 36.65, 0, 0, 57.62, 57.62),
    ("Equal average", 0, 0, 176.31, 176.31, 0, 0, 181.54, 181.54), ("Median", 0, 0, 176.31, 176.31, 0, 0, 181.54, 181.54),
    ("FairAMO", 0, 0, 30.32, 30.32, 0, 0, 40.29, 40.29), ("TSOrchestra", 0, .06, 251.99, 252.05, 0, .08, 229.20, 229.28),
    ("TimeRouter", 2.54, .15, 251.99, 254.68, 2.10, .21, 229.20, 231.51),
    ("CATS-Syn", .51, .01, 76.31, 76.83, .62, .03, 98.79, 99.44), ("CATS", .51, .04, 85.90, 86.45, .62, .13, 116.09, 116.84)])
TABLE_3 = _t([(b, c) for b in (_G, _F) for c in ("Training windows", "Foundation models (GPU hours)", "Selection method (CPU hours)")], [
    ("FairAMO", 473280, 23.1, "<0.1", 144070, 6.1, "<0.1"), ("TSOrchestra", 159376, 8.0, "<0.1", 51604, 2.2, "<0.1"),
    ("TimeRouter (estimate)", 310000, 15.2, "0.3", 0, 0.0, "0"), ("CATS-Syn", 29997, 1.6, "0.6", 0, 0.0, "0"),
    ("CATS", 318744, 15.9, "24.5", 102276, 4.3, "0.3")])
_R = [(b, c) for b in (_G, _F) for c in ("Model runs", "MASE", "CRPS", "Inference (ms)")]
TABLE_4 = _t(_R, [
    ("Most likely model only", 1, .6903, .4799, 33.6, 1, .6365, .5040, 39.1), ("All four, equal weights", 4, .6893, .4772, 176.3, 4, .6527, .5047, 181.5),
    ("All four, probability weights", 4, .6808, .4703, 176.3, 4, .6331, .4917, 181.5),
    ("Confidence rule (CATS)", 2.32, .6752, .4667, 85.9, 2.94, .6216, .4872, 116.1)])
TABLE_5 = pd.DataFrame({"MASE": [.6772, .6767], "CRPS": [.4695, .4686], "Model runs": [2.04, 2.03], "Characteristics (ms)": [150.23, .51],
                        "Inference (ms)": [76.35, 76.70]}, index=["885 characteristics", "38 characteristics"])
TABLE_6 = pd.DataFrame({"Windows": [282128, 366912 - 282128, 366912, 136907, 21193, 158100], "Confidence (%)": [37.0, 60.4, 42.4, 32.7, 53.5, 35.5],
                        "First choice is the best (%)": [35.5, 48.2, 38.4, 31.0, 49.1, 33.4]},
                       index=pd.MultiIndex.from_product([(_G, _F), ("Below T", "At or above T", "All")]))
TABLE_7 = _t(_R, [("CATS, cheaper thresholds", 2.07, .6765, .4683, 77.9, 1.69, .6262, .4913, 64.2),
                  ("CATS", 2.32, .6752, .4667, 85.9, 2.94, .6216, .4872, 116.1)])
TABLE_8 = _t(_R, [("CATS, learned gate", 2.00, .6799, .4699, 75.1, 2.54, .6235, .4898, 99.2),
                  ("CATS, threshold T", 2.32, .6752, .4667, 85.9, 2.94, .6216, .4872, 116.1)])
TABLE_9 = _t([(b, c) for b in (_G, _F) for c in ("Model runs", "MASE", "CRPS")], [
    ("Past data of the tested benchmark", 2.37, .6752, .4679, 2.95, .6246, .4871), ("+ 10,000 synthetic series", 2.34, .6746, .4674, 2.98, .6246, .4854),
    ("+ 30,000 synthetic series", 2.34, .6741, .4690, 2.76, .6261, .4898), ("+ 60,000 synthetic series", 2.93, .6731, .4674, 2.71, .6260, .4880),
    ("Past data of both benchmarks", 2.91, .6763, .4685, 1.78, .6275, .4882),
    ("Both benchmarks + 30,000 synthetic series", 3.02, .6758, .4678, 2.92, .6264, .4869)])
TIMEROUTER = {"gift_eval": dict(mase=.6770, crps=.4720, models=4, characteristics_ms=2.54), "fev_bench": dict(mase=.6391, crps=.4984, models=4)}
BEST_SINGLE_MODEL = {"gift_eval": dict(mase=.7015, crps=.4830), "fev_bench": dict(mase=.6592, crps=.5127)}
# mean over the five samples at 30,000 series (Section 5.3.6)
CATS_SYN_MEAN = {"gift_eval": dict(mase=.6888, crps=.4709), "fev_bench": dict(mase=.6583, crps=.5072)}
