import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import forecast as f


@pytest.fixture(scope="module")
def sales():
    return f.wide(f.load())


def test_panel_is_complete(sales):
    assert sales.shape == (143, 45) and not sales.isna().any().any()


def test_wape():
    assert f.wape([100, 100], [90, 120]) == pytest.approx(0.15)


@pytest.mark.parametrize("name", f.MODELS)
def test_models_never_see_the_future(sales, name):
    """Changing the weeks after the cut-off must not change the forecast."""
    cut = 125
    altered = sales.copy()
    altered.iloc[cut:] *= 10
    a, b = (f.MODELS[name](s.iloc[:cut], f.HORIZON) for s in (sales, altered))
    assert a.shape == (12, 45) and np.allclose(a, b) and np.isfinite(a).all()


def test_seasonal_naive_repeats_last_year(sales):
    assert np.allclose(f.seasonal_naive(sales, 12), sales.to_numpy()[-52:-40])
