import numpy as np

from cats.synthetic.generic import draw, series


def test_series_are_reproducible_and_well_formed():
    for i in range(20):
        y, d = series(i)
        z, _ = series(i)
        np.testing.assert_array_equal(y, z)
        assert len(y) == d["length"] + d["horizon"] and not np.isnan(y[-d["horizon"]:]).any()


def test_groups_are_varied():
    assert len({draw(i)["config"] for i in range(300)}) == 17
