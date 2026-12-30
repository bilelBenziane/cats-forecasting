import os

import pytest

from cats.demo import make


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """Small artificial data with stand-in forecasts. Set CATS_TEST_DEMO to a folder made by `cats demo` to reuse it."""
    home = os.environ.get("CATS_TEST_DEMO") or str(tmp_path_factory.mktemp("home"))
    os.environ["CATS_HOME"] = home
    if not os.path.exists(os.path.join(home, "DEMO")):
        make()
    return home
