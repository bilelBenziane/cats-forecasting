"""Season length of a frequency string (the GluonTS defaults)."""
import re

BASE = {"S": 3600, "T": 1440, "H": 24, "D": 1, "W": 1, "M": 12, "Q": 4, "A": 1, "Y": 1}
ALIAS = {"MIN": "T", "MS": "M", "QS": "Q", "YS": "A", "AS": "A", "YE": "A", "ME": "M", "QE": "Q"}


def season_length(freq):
    """'H' -> 24, '15T' -> 96, '10S' -> 360, 'D' and 'W' -> 1, 'M' -> 12, 'Q-DEC' -> 4."""
    m = re.match(r"^(\d*)([A-Za-z]+)", freq.split("-")[0])
    mult, base = int(m.group(1) or 1), m.group(2).upper()
    s = BASE.get(ALIAS.get(base, base), 1)
    return s // mult if s % mult == 0 else 1
