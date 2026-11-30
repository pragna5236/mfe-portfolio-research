"""Corrected efficient-frontier and cumulative-return plots for notebook 1.

Fixes: (1) return AND covariance are annualised on the same basis, so volatility is reported as an annual
standard deviation (not a daily variance); (2) only the efficient branch (from the global minimum-variance
portfolio upward) is drawn; (3) every line in the cumulative plot is labelled.
Usage in the notebook:  from stage1_plot_fixes import efficient_frontier, plot_frontier, plot_cumulative
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize


def _annualised(returns: pd.DataFrame, periods: int):
    return returns.mean().to_numpy() * periods, returns.cov().to_numpy() * periods


def _solve(cov, n, cap, target=None, mu=None):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if target is not None:
        cons.append({"type": "eq", "fun": lambda w: w @ mu - target})
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * cov @ w,
                   bounds=[(0.0, cap)] * n, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    if not res.success:
        raise RuntimeError(f"optimiser failed: {res.message}")
    return res.x


def efficient_frontier(returns: pd.DataFrame, n_points: int = 40, cap: float = 1.0, periods: int = 252) -> pd.DataFrame:
    """Long-only frontier with per-asset cap. Columns: ret, vol (both annualised) and one weight column per asset."""
    mu, cov = _annualised(returns, periods)
    n = len(mu)
    if cap * n < 1.0 - 1e-12:
        raise ValueError("cap is infeasible for this number of assets")
    w_min = _solve(cov, n, cap)
    top = linprog(-mu, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(0.0, cap)] * n, method="highs")
    rows = []
    for t in np.linspace(w_min @ mu, -top.fun, n_points):
        w = w_min if t <= w_min @ mu + 1e-12 else _solve(cov, n, cap, t, mu)
        rows.append({"ret": float(w @ mu), "vol": float(np.sqrt(w @ cov @ w)), **dict(zip(returns.columns, w))})
    return pd.DataFrame(rows)


def plot_frontier(frontier: pd.DataFrame, ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    ax.plot(frontier.vol, frontier.ret, "o-", ms=3, label="Efficient frontier (long-only)")
    ax.scatter(frontier.vol.iloc[0], frontier.ret.iloc[0], color="crimson", zorder=3, label="Minimum variance")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0)); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Annualised volatility"); ax.set_ylabel("Annualised return"); ax.set_title("Efficient frontier"); ax.grid(alpha=.3); ax.legend()
    return ax


def plot_cumulative(series: dict[str, pd.Series], ax=None, title="Growth of 1", log=False):
    """series maps a label to a daily-return Series; every line is labelled in the legend."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(10, 5))[1]
    for label, r in series.items():
        ax.plot((1 + r).cumprod(), label=label)
    if log:
        ax.set_yscale("log")
    ax.set_title(title); ax.set_ylabel("Growth of 1"); ax.grid(alpha=.3); ax.legend()
    return ax
