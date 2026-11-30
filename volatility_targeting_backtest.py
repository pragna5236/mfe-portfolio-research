"""Volatility-targeted extension to the fair ensemble backtest.

Run from the admissions_case_study directory:
    python volatility_targeting_backtest.py

The volatility target and leverage/financing assumptions are fixed in advance.
Exposure at each rebalance uses only the prior 60 daily strategy returns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fair_walk_forward_backtest import (
    LOOKBACK_DAYS,
    REBALANCE_DAYS,
    TRADING_DAYS,
    TRANSACTION_COST,
    _metrics,
    load_adjusted_prices,
    run_comparison,
    run_rolling_strategy,
)

VOLATILITY_TARGET = 0.10
VOLATILITY_LOOKBACK_DAYS = 60
MAX_EXPOSURE = 1.50
BORROWING_RATE = 0.05


def run_volatility_targeting_comparison(
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Compare the fixed ensemble with its volatility-targeted overlay.

    Returns metrics, aligned test returns, daily exposure, and frozen
    pre-test ensemble weights.
    """
    prices = prices.sort_index().dropna(how="any")
    _, test_returns, calibration = run_comparison(prices)
    if "Ensemble" not in test_returns or "S&P500" not in test_returns:
        raise ValueError("The fair comparison must include Ensemble and S&P500.")

    returns = prices.pct_change().dropna(how="any")
    test_start_index = returns.index.get_loc(test_returns.index[0])
    periods_before_test = (
        (VOLATILITY_LOOKBACK_DAYS + REBALANCE_DAYS - 1) // REBALANCE_DAYS
    ) * REBALANCE_DAYS
    history_start = test_start_index - periods_before_test
    if history_start < LOOKBACK_DAYS:
        raise ValueError("Not enough pre-test history for volatility estimation.")

    # Align this pre-test run's rebalance schedule with the fixed test schedule.
    historical_returns, _ = run_rolling_strategy(
        prices,
        returns,
        start=history_start,
        strategy_name="Ensemble",
        meta_weights=calibration.weights,
    )
    pretest_returns = historical_returns.loc[
        historical_returns.index < test_returns.index[0]
    ]
    full_returns = pd.concat([pretest_returns, test_returns["Ensemble"]])
    realized_volatility = (
        full_returns.rolling(VOLATILITY_LOOKBACK_DAYS)
        .std(ddof=1)
        .shift(1)
        * np.sqrt(TRADING_DAYS)
    )

    exposure = pd.Series(index=test_returns.index, dtype=float, name="Exposure")
    exposure_changes = pd.Series(0.0, index=test_returns.index, name="ExposureTurnover")
    previous_exposure = 0.0
    for rebalance in range(0, len(test_returns), REBALANCE_DAYS):
        date = test_returns.index[rebalance]
        estimated_volatility = realized_volatility.loc[date]
        if not np.isfinite(estimated_volatility) or estimated_volatility <= 0:
            raise ValueError(f"Invalid pre-rebalance volatility estimate at {date}.")
        new_exposure = float(
            np.clip(
                VOLATILITY_TARGET / estimated_volatility,
                0.0,
                MAX_EXPOSURE,
            )
        )
        end = min(rebalance + REBALANCE_DAYS, len(test_returns))
        exposure.iloc[rebalance:end] = new_exposure
        exposure_changes.iloc[rebalance] = abs(new_exposure - previous_exposure)
        previous_exposure = new_exposure

    targeted_returns = (
        exposure * test_returns["Ensemble"]
        - exposure_changes * TRANSACTION_COST
        - (exposure - 1.0).clip(lower=0.0) * BORROWING_RATE / TRADING_DAYS
    )
    daily_returns = test_returns[["Ensemble", "S&P500"]].copy()
    daily_returns["VolTargetedEnsemble"] = targeted_returns

    metrics_rows = {}
    for strategy in daily_returns.columns:
        metrics_rows[strategy] = _metrics(daily_returns[strategy])
    metrics = pd.DataFrame.from_dict(metrics_rows, orient="index")
    metrics.index.name = "Strategy"
    metrics["TotalExposureTurnover"] = np.nan
    metrics.loc["VolTargetedEnsemble", "TotalExposureTurnover"] = (
        exposure_changes.sum()
    )

    if not daily_returns.index.equals(test_returns.index):
        raise RuntimeError("The volatility-targeted results are not date-aligned.")
    if (exposure < 0).any() or (exposure > MAX_EXPOSURE + 1e-12).any():
        raise RuntimeError("Exposure violates the configured leverage bounds.")
    if not np.isfinite(daily_returns.to_numpy()).all():
        raise RuntimeError("The test returns contain non-finite values.")

    return metrics, daily_returns, exposure, calibration.weights


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    prices = load_adjusted_prices()
    metrics, daily_returns, exposure, weights = (
        run_volatility_targeting_comparison(prices)
    )

    metrics_path = output_dir / "volatility_targeting_metrics.csv"
    returns_path = output_dir / "volatility_targeting_daily_returns.csv"
    exposure_path = output_dir / "volatility_targeting_exposure.csv"
    metrics.to_csv(metrics_path)
    daily_returns.to_csv(returns_path, index_label="Date")
    exposure.to_csv(exposure_path, header=True, index_label="Date")

    print(f"Test dates: {daily_returns.index[0].date()} to {daily_returns.index[-1].date()}")
    print(f"Pre-test ensemble weights:\n{weights.round(4).to_string()}")
    print(
        "\nVolatility overlay assumptions: "
        f"target={VOLATILITY_TARGET:.0%}, "
        f"lookback={VOLATILITY_LOOKBACK_DAYS} days, "
        f"max exposure={MAX_EXPOSURE:.2f}x, "
        f"borrowing rate={BORROWING_RATE:.0%}, "
        f"transaction cost={TRANSACTION_COST:.2%} per turnover"
    )
    print("\nCommon-date test results:")
    print(metrics.round(4).to_string())
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved daily returns: {returns_path}")
    print(f"Saved exposure: {exposure_path}")


if __name__ == "__main__":
    main()
