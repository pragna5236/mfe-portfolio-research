"""Fair, leakage-controlled comparison for the portfolio case study.

Run from the admissions_case_study directory:
    python fair_walk_forward_backtest.py

The final test period is never used to fit the ensemble meta-weights. At each
test rebalance, asset weights are estimated using prices available through the
previous close and are applied to subsequent daily returns.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


START_DATE = "2015-01-01"
END_DATE = None
TEST_START = "2022-01-03"
LOOKBACK_DAYS = 240
VALIDATION_DAYS = 63
REBALANCE_DAYS = 21
TRADING_DAYS = 252
MAX_ASSET_WEIGHT = 0.50
TRANSACTION_COST = 0.001

# Preserve the original research universe except for ^VIX. The VIX index is
# not directly investable. The remaining index series are still proxies, not
# executable securities; see the README before interpreting this as live P&L.
TICKERS = {
    "^GSPC": "S&P500",
    "^DJI": "Dow Jones",
    "^IXIC": "Nasdaq",
    "^RUT": "Russell 2000",
    "^FTSE": "FTSE",
    "^N225": "Nikkei",
    "^HSI": "Hang Seng",
    "^KS11": "Kospi",
    "^STI": "STI",
    "GLD": "Gold",
    "TLT": "TLT 30yr",
    "TLH": "TLH 10yr",
    "SHY": "SHY 3yr",
}
BENCHMARK = "S&P500"

StrategyWeights = dict[str, pd.Series]


@dataclass(frozen=True)
class ValidationResult:
    weights: pd.Series
    fold_count: int
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp


def load_adjusted_prices(
    tickers: dict[str, str] = TICKERS,
    start: str = START_DATE,
    end: str | None = END_DATE,
) -> pd.DataFrame:
    """Download adjusted closes and retain a common, complete date panel.

    If the environment variable PRICE_SNAPSHOT points to a CSV written by save_price_snapshot, that file is
    used instead of downloading, so results can be reproduced exactly without network access.
    """
    snapshot = os.environ.get("PRICE_SNAPSHOT")
    if snapshot:
        return read_price_snapshot(snapshot)
    import yfinance as yf

    frames = []
    for ticker, name in tickers.items():
        history = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
        if history.empty or "Close" not in history:
            raise RuntimeError(f"No adjusted close data returned for {ticker}.")
        close = history["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        frames.append(close.rename(name))

    prices = pd.concat(frames, axis=1).sort_index().dropna(how="any")
    if prices.empty:
        raise ValueError("No dates have complete price data for every asset.")
    if BENCHMARK not in prices:
        raise ValueError(f"Benchmark {BENCHMARK!r} is missing from the prices.")
    return prices


def save_price_snapshot(prices: pd.DataFrame, path: str | Path) -> None:
    """Write the adjusted-close panel to CSV for exact reproduction later."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, index_label="Date")


def read_price_snapshot(path: str | Path) -> pd.DataFrame:
    prices = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index().dropna(how="any")
    if prices.empty or BENCHMARK not in prices:
        raise ValueError(f"Snapshot {path} is empty or is missing the {BENCHMARK!r} column.")
    return prices


def normalize_weights(weights: pd.Series) -> pd.Series:
    weights = pd.Series(weights, dtype=float).replace([np.inf, -np.inf], np.nan)
    weights = weights.fillna(0.0).clip(lower=0.0)
    total = weights.sum()
    if total <= 0:
        return pd.Series(1.0 / len(weights), index=weights.index)
    return weights / total


def cap_weights(weights: pd.Series, cap: float = MAX_ASSET_WEIGHT) -> pd.Series:
    """Project long-only weights onto the simplex with a true per-asset cap."""
    weights = normalize_weights(weights)
    if cap <= 0 or cap * len(weights) < 1.0 - 1e-12:
        raise ValueError("The maximum weight is infeasible for this asset count.")

    original = weights.to_numpy()
    bounded = np.zeros_like(original)
    remaining = np.ones(len(original), dtype=bool)
    budget = 1.0
    while remaining.any():
        scores = original[remaining]
        if scores.sum() <= 0:
            proposed = np.full(scores.shape, budget / scores.size)
        else:
            proposed = budget * scores / scores.sum()
        over_cap = proposed > cap + 1e-12
        indices = np.flatnonzero(remaining)
        if not over_cap.any():
            bounded[indices] = proposed
            break
        capped_indices = indices[over_cap]
        bounded[capped_indices] = cap
        remaining[capped_indices] = False
        budget = 1.0 - bounded[~remaining].sum()
    return pd.Series(bounded / bounded.sum(), index=weights.index)


def _solve_weights(
    objective: Callable[[np.ndarray], float],
    assets: list[str],
    initial: np.ndarray | None = None,
) -> pd.Series:
    n_assets = len(assets)
    if MAX_ASSET_WEIGHT * n_assets < 1.0:
        raise ValueError("MAX_ASSET_WEIGHT is infeasible for this universe.")
    if initial is None:
        initial = np.full(n_assets, 1.0 / n_assets)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, MAX_ASSET_WEIGHT)] * n_assets,
        constraints=({"type": "eq", "fun": lambda weights: weights.sum() - 1.0},),
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Portfolio optimization failed: {result.message}")
    return pd.Series(result.x, index=assets)


def _minimum_variance(covariance: np.ndarray, assets: list[str]) -> pd.Series:
    return _solve_weights(
        lambda weights: float(weights @ covariance @ weights),
        assets,
    )


def _risk_parity(covariance: np.ndarray, assets: list[str]) -> pd.Series:
    def objective(weights: np.ndarray) -> float:
        marginal = covariance @ weights
        contributions = weights * marginal
        total = contributions.sum()
        if total <= 0:
            return 1e6
        shares = contributions / total
        return float(np.square(shares - 1.0 / len(weights)).sum())

    return _solve_weights(objective, assets)


def _max_sharpe(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    assets: list[str],
) -> pd.Series:
    def objective(weights: np.ndarray) -> float:
        volatility = float(np.sqrt(max(weights @ covariance @ weights, 0.0)))
        if volatility <= 1e-12:
            return 1e6
        return -float(weights @ expected_returns / volatility)

    return _solve_weights(objective, assets)


def build_strategy_weights(
    train_prices: pd.DataFrame,
) -> StrategyWeights:
    """Fit the eight strategies using only the supplied historical prices."""
    returns = train_prices.pct_change().dropna()
    if len(returns) < 2:
        raise ValueError("At least two historical returns are needed.")

    assets = list(returns.columns)
    sample_cov = returns.cov().to_numpy() * TRADING_DAYS
    lw_cov = LedoitWolf().fit(returns.to_numpy()).covariance_ * TRADING_DAYS
    mean_returns = returns.mean().to_numpy() * TRADING_DAYS
    vols = np.sqrt(np.maximum(np.diag(lw_cov), 1e-12))

    equal_weight = pd.Series(1.0 / len(assets), index=assets)
    inverse_vol = normalize_weights(pd.Series(1.0 / vols, index=assets))

    momentum = (train_prices.iloc[-1] / train_prices.iloc[0] - 1.0).clip(lower=0.0)
    if momentum.sum() <= 0:
        momentum = pd.Series(1.0, index=assets)

    # Black-Litterman-inspired posterior, preserving the original notebook's
    # inverse-volatility market proxy and historical-mean views.
    tau = 0.05
    risk_aversion = 2.5
    market_weights = inverse_vol.reindex(assets).to_numpy()
    prior = risk_aversion * (lw_cov @ market_weights)
    views = mean_returns
    tau_cov = tau * lw_cov
    omega = np.diag(np.maximum(np.diag(tau_cov), 1e-10))
    middle = np.linalg.pinv(tau_cov) + np.linalg.pinv(omega)
    posterior = np.linalg.pinv(middle) @ (
        np.linalg.pinv(tau_cov) @ prior + np.linalg.pinv(omega) @ views
    )
    bl_weights = _max_sharpe(posterior, lw_cov, assets)

    return {
        "EqualWeight": cap_weights(equal_weight),
        "MinVarSample": _minimum_variance(sample_cov, assets),
        "MinVarLedoitWolf": _minimum_variance(lw_cov, assets),
        "InvVol": cap_weights(inverse_vol),
        "RiskParity": _risk_parity(lw_cov, assets),
        "MeanVariance": _max_sharpe(mean_returns, lw_cov, assets),
        "BlackLitterman": bl_weights,
        "Momentum": cap_weights(normalize_weights(momentum)),
    }


def _fit_meta_weights_on_past_folds(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    cutoff: int,
    lookback_days: int = LOOKBACK_DAYS,
    validation_days: int = VALIDATION_DAYS,
) -> ValidationResult:
    """Fit ensemble weights using validation folds strictly before cutoff."""
    fold_returns = []
    validation_dates = []
    fold_starts = range(
        lookback_days,
        cutoff - validation_days + 1,
        validation_days,
    )
    for start in fold_starts:
        end = start + validation_days
        training_prices = prices.iloc[start - lookback_days : start + 1]
        validation_returns = returns.iloc[start:end]
        strategies = build_strategy_weights(training_prices)
        fold = pd.DataFrame({
            name: validation_returns.dot(weights.reindex(returns.columns))
            for name, weights in strategies.items()
        })
        fold_returns.append(fold)
        validation_dates.extend(fold.index)

    if not fold_returns:
        raise ValueError(
            "Not enough pre-test history for a validation fold. "
            "Use an earlier TEST_START or a shorter validation period."
        )

    history = pd.concat(fold_returns).dropna()
    strategy_names = list(history.columns)

    def negative_sharpe(candidate: np.ndarray) -> float:
        candidate = np.maximum(candidate, 0.0)
        total = candidate.sum()
        if total <= 0:
            return 1e6
        candidate = candidate / total
        blended = history.to_numpy() @ candidate
        volatility = blended.std(ddof=1) * np.sqrt(TRADING_DAYS)
        if volatility <= 1e-12:
            return 1e6
        sharpe = blended.mean() * TRADING_DAYS / volatility
        return -float(sharpe)

    n_strategies = len(strategy_names)
    initial = np.full(n_strategies, 1.0 / n_strategies)
    result = minimize(
        negative_sharpe,
        initial,
        method="SLSQP",
        bounds=[(0.0, 0.50)] * n_strategies,
        constraints=({"type": "eq", "fun": lambda weights: weights.sum() - 1.0},),
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Meta-weight optimization failed: {result.message}")

    return ValidationResult(
        weights=normalize_weights(pd.Series(result.x, index=strategy_names)),
        fold_count=len(fold_returns),
        validation_start=pd.Timestamp(validation_dates[0]),
        validation_end=pd.Timestamp(validation_dates[-1]),
    )


def _metrics(net_returns: pd.Series) -> dict[str, float]:
    net_returns = net_returns.dropna()
    if net_returns.empty:
        raise ValueError("Cannot calculate metrics for an empty return series.")
    equity = (1.0 + net_returns).cumprod()
    years = len(net_returns) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1.0 / years) - 1.0
    volatility = net_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (
        (net_returns.mean() * TRADING_DAYS) / volatility
        if volatility > 0
        else np.nan
    )
    drawdown = equity / equity.cummax() - 1.0
    return {
        "CAGR": float(cagr),
        "AnnualVolatility": float(volatility),
        "Sharpe_rf0": float(sharpe),
        "MaxDrawdown": float(drawdown.min()),
        "Observations": int(len(net_returns)),
    }


def run_rolling_strategy(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    start: int,
    strategy_name: str | None,
    meta_weights: pd.Series | None = None,
    lookback_days: int = LOOKBACK_DAYS,
    rebalance_days: int = REBALANCE_DAYS,
    transaction_cost: float = TRANSACTION_COST,
) -> tuple[pd.Series, pd.Series]:
    """Run one strategy on common dates; each rebalance uses prior-close data."""
    portfolio_returns = pd.Series(0.0, index=returns.index[start:])
    turnover = pd.Series(0.0, index=returns.index[start:])
    previous_weights = pd.Series(0.0, index=prices.columns)

    for rebalance in range(start, len(returns), rebalance_days):
        # Return row i is P[i+1]/P[i]-1. Training ends at P[i], so no return
        # from the upcoming holding period can enter the weight estimate.
        history_start = max(0, rebalance - lookback_days)
        training_prices = prices.iloc[history_start : rebalance + 1]
        if len(training_prices) < lookback_days + 1:
            raise ValueError("Insufficient lookback prices at a test rebalance.")

        strategy_weights = build_strategy_weights(training_prices)
        if strategy_name == "Ensemble":
            if meta_weights is None:
                raise ValueError("Meta-weights are required for the ensemble.")
            weights = pd.Series(0.0, index=prices.columns)
            for name, contribution in meta_weights.items():
                weights = weights.add(
                    strategy_weights[name].reindex(prices.columns).fillna(0.0)
                    * contribution,
                    fill_value=0.0,
                )
        elif strategy_name == "S&P500":
            weights = pd.Series(0.0, index=prices.columns)
            weights[BENCHMARK] = 1.0
        else:
            weights = strategy_weights[strategy_name].reindex(prices.columns)

        if strategy_name != "S&P500":
            weights = cap_weights(weights)
        end = min(rebalance + rebalance_days, len(returns))
        period_returns = returns.iloc[rebalance:end].dot(weights)
        portfolio_returns.loc[period_returns.index] = period_returns
        turnover.loc[period_returns.index[0]] = (weights - previous_weights).abs().sum()
        previous_weights = weights

    # Initial investment and subsequent rebalances use the same one-way cost
    # convention for every portfolio, including the buy-and-hold benchmark.
    net_returns = portfolio_returns.copy()
    active_rebalances = turnover[turnover > 0]
    net_returns.loc[active_rebalances.index] -= active_rebalances * transaction_cost
    return net_returns, turnover


def run_comparison(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, ValidationResult]:
    """Calibrate before the split, then compare every method on shared test dates."""
    prices = prices.sort_index().dropna(how="any")
    returns = prices.pct_change().dropna(how="any")
    test_dates = returns.index[returns.index >= pd.Timestamp(TEST_START)]
    if test_dates.empty:
        raise ValueError(f"No return observations found on or after {TEST_START}.")
    test_start_index = returns.index.get_loc(test_dates[0])

    calibration = _fit_meta_weights_on_past_folds(
        prices,
        returns,
        cutoff=test_start_index,
    )
    strategy_names = list(calibration.weights.index)
    comparison_names = strategy_names + ["Ensemble", "S&P500"]

    results = {}
    turnover_results = {}
    for name in comparison_names:
        net_returns, turnover = run_rolling_strategy(
            prices,
            returns,
            start=test_start_index,
            strategy_name=name,
            meta_weights=calibration.weights if name == "Ensemble" else None,
        )
        results[name] = net_returns
        turnover_results[name] = turnover

    daily_returns = pd.DataFrame(results).dropna(how="any")
    if daily_returns.index[0] != test_dates[0]:
        raise RuntimeError("Strategies do not share the expected test start date.")
    if not daily_returns.index.equals(pd.Index(test_dates)):
        raise RuntimeError("Strategies and benchmark are not aligned to identical test dates.")

    metric_rows = {}
    for name in daily_returns.columns:
        metric_rows[name] = _metrics(daily_returns[name])
        active = turnover_results[name].loc[daily_returns.index]
        metric_rows[name]["TotalTurnover"] = float(active.sum())
        metric_rows[name]["AverageTurnoverPerRebalance"] = (
            float(active[active > 0].mean()) if (active > 0).any() else 0.0
        )

    metrics = pd.DataFrame.from_dict(metric_rows, orient="index")
    metrics.index.name = "Strategy"
    return metrics, daily_returns, calibration


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    prices = load_adjusted_prices()
    metrics, daily_returns, calibration = run_comparison(prices)

    metrics_path = output_dir / "fair_comparison_metrics.csv"
    returns_path = output_dir / "fair_comparison_daily_returns.csv"
    weights_path = output_dir / "pretest_ensemble_weights.csv"

    metrics.to_csv(metrics_path)
    daily_returns.to_csv(returns_path, index_label="Date")
    calibration.weights.rename("Weight").to_csv(weights_path, header=True)

    print(f"Common price dates: {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"Holdout return dates: {daily_returns.index[0].date()} to {daily_returns.index[-1].date()}")
    print(f"Aligned test observations per strategy: {len(daily_returns)}")
    print(
        "Meta-weight validation folds (pre-test only): "
        f"{calibration.fold_count}, "
        f"{calibration.validation_start.date()} to {calibration.validation_end.date()}"
    )
    print("\nPre-test ensemble weights:")
    print(calibration.weights.round(4).to_string())
    print("\nCommon-date, net-of-cost test results:")
    print(metrics.round(4).to_string())
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved daily returns: {returns_path}")
    print(f"Saved pre-test ensemble weights: {weights_path}")


if __name__ == "__main__":
    main()
