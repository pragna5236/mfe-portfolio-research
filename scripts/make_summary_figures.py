"""Regenerates figures/fair_comparison_cumulative.png and figures/volatility_targeting_overlay.png from the result CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "figures").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})

r = pd.read_csv(ROOT / "fair_comparison_daily_returns.csv", index_col="Date", parse_dates=True)
c = (1 + r).cumprod()
fig, ax = plt.subplots(figsize=(11, 5))
for k in ["EqualWeight", "MeanVariance", "MinVarLedoitWolf"]:
    ax.plot(c.index, c[k], lw=1, alpha=.5, label=k)
ax.plot(c.index, c["S&P500"], color="#d9480f", lw=2.2, label="S&P 500 (buy and hold)")
ax.plot(c.index, c["Ensemble"], color="#1c5fd4", lw=2.6, label="Pre-test calibrated ensemble")
ax.set_title("Held-out test: cumulative net returns, 2022-01-04 to 2026-11-27")
ax.set_ylabel("Growth of 1"); ax.legend(frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(ROOT / "figures/fair_comparison_cumulative.png", dpi=130, facecolor="white")

v = pd.read_csv(ROOT / "volatility_targeting_daily_returns.csv", index_col="Date", parse_dates=True)
e = pd.read_csv(ROOT / "volatility_targeting_exposure.csv", index_col="Date", parse_dates=True)["Exposure"]
cv = (1 + v).cumprod()
fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
a.plot(cv.index, cv["S&P500"], color="#d9480f", lw=2, label="S&P 500")
a.plot(cv.index, cv["Ensemble"], color="#1c5fd4", lw=2.2, label="Fixed ensemble")
a.plot(cv.index, cv["VolTargetedEnsemble"], color="#2b8a3e", lw=2.2, label="Volatility-targeted ensemble")
a.set_title("10% volatility target vs fixed ensemble (same 1,028 test days)"); a.set_ylabel("Growth of 1"); a.legend(frameon=False)
b.plot(e.index, e, color="#555", lw=1.4); b.axhline(1, color="k", lw=.8, ls="--"); b.set_ylabel("Exposure (x)"); b.set_ylim(0, 1.7)
fig.tight_layout(); fig.savefig(ROOT / "figures/volatility_targeting_overlay.png", dpi=130, facecolor="white")
print("figures written")
