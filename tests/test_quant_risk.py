"""The quant_risk support package (used by notebook 01 through functions.py) must import and work."""
import importlib

import numpy as np
import pandas as pd
import pytest

for dep in ("empyrical", "pypfopt", "quandl", "statsmodels"):
    pytest.importorskip(dep)

MODULES = ["statistics.financial_ratios", "statistics.annualize", "statistics.statistics", "statistics.summarize", "statistics.tests",
           "statistics.VaR", "portfolio.portfolio", "portfolio.regime_signal", "models.time_series", "models.regression", "utils.plot", "utils.fetch_data"]


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports(name):
    importlib.import_module(f"quant_risk.{name}")


def test_functions_module_imports_and_optimiser_works():
    import functions
    rng = np.random.default_rng(0)
    a = rng.normal(size=(300, 6))
    cov = np.cov(a, rowvar=False) * 0.0004 + np.eye(6) * 0.0002
    er = np.linspace(0.04, 0.12, 6)
    w = functions.minimise_volatility(0.08, er, cov)
    assert w.sum() == pytest.approx(1.0, abs=1e-6) and w.min() >= -1e-9 and w.max() <= 0.2 + 1e-6
    assert w @ er == pytest.approx(0.08, abs=1e-6)


def test_sharpe_ratio_on_synthetic_prices_is_finite():
    from quant_risk.statistics import financial_ratios as ratios
    prices = pd.Series(100 * np.cumprod(1 + np.random.default_rng(1).normal(0.0004, 0.01, 500)))
    assert np.isfinite(ratios.sharpe_ratio(prices))
