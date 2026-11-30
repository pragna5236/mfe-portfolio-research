import numpy as np
import pandas as pd
import pytest

from stage1_plot_fixes import efficient_frontier, plot_cumulative, plot_frontier


def make_returns(n=1500, k=6, seed=1):
    rng = np.random.default_rng(seed)
    cols = [f"A{i}" for i in range(k)]
    mean = np.linspace(0.0001, 0.0006, k)
    vol = np.linspace(0.004, 0.012, k)
    return pd.DataFrame(rng.normal(mean, vol, size=(n, k)), columns=cols)


def test_frontier_is_annualised_efficient_and_feasible():
    r = make_returns()
    f = efficient_frontier(r, n_points=15, cap=0.5)
    weights = f[list(r.columns)]
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-6) and (weights.min() >= -1e-9).all() and (weights.max() <= 0.5 + 1e-6).all()
    assert (np.diff(f.ret) > 0).all() and (np.diff(f.vol) > -1e-9).all()        # efficient branch only
    w0 = weights.iloc[0].to_numpy()
    assert f.vol.iloc[0] == pytest.approx(np.sqrt(w0 @ (r.cov().to_numpy() * 252) @ w0))
    assert 0.02 < f.vol.iloc[0] < 0.5                                           # annual volatility, not a daily variance
    assert f.ret.iloc[-1] <= (r.mean() * 252).max() + 1e-9


def test_plots_render_with_labels():
    import matplotlib
    matplotlib.use("Agg")
    r = make_returns()
    ax = plot_frontier(efficient_frontier(r, n_points=6))
    assert ax.get_xlabel() == "Annualised volatility"
    ax2 = plot_cumulative({"A": r["A0"], "B": r["A1"]})
    assert [t.get_text() for t in ax2.get_legend().get_texts()] == ["A", "B"]


def test_infeasible_cap_is_rejected():
    with pytest.raises(ValueError):
        efficient_frontier(make_returns(), cap=0.1)
