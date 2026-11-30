"""Credibility tests for the walk-forward backtest: no look-ahead, hard weight caps, one-off costs, alignment."""
import numpy as np
import pandas as pd
import pytest

import fair_walk_forward_backtest as bt

ASSETS = list(bt.TICKERS.values())
LOOKBACK, REBAL, START = 60, 21, 60


def synthetic_prices(n=320, seed=0, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0003, 0.008, size=(n, 1))
    rets = common + rng.normal(0.0001, 0.006, size=(n, len(ASSETS)))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=pd.bdate_range(start, periods=n), columns=ASSETS)


def run(prices, name, meta=None):
    returns = prices.pct_change().dropna()
    return bt.run_rolling_strategy(prices, returns, START, name, meta, lookback_days=LOOKBACK, rebalance_days=REBAL)


META = pd.Series({"MinVarLedoitWolf": 0.5, "RiskParity": 0.3, "InvVol": 0.2})


def is_causal(prices, name, meta=None, cut=200):
    """Scramble every price from row `cut` onward. A causal strategy cannot change any return earned before then."""
    rng = np.random.default_rng(99)
    shocked = prices.copy()
    shocked.iloc[cut:] = shocked.iloc[cut:].to_numpy() * rng.uniform(0.5, 1.5, size=shocked.iloc[cut:].shape)
    a, _ = run(prices, name, meta)
    b, _ = run(shocked, name, meta)
    k = cut - 1 - START                      # returns row i uses prices i and i+1, so rows < cut-1 are untouched
    assert k > 2 * REBAL, "test window must span several rebalances"
    same_before = np.allclose(a.iloc[:k].to_numpy(), b.iloc[:k].to_numpy(), atol=1e-12)
    differs_after = not np.allclose(a.iloc[k:].to_numpy(), b.iloc[k:].to_numpy())
    assert differs_after, "the perturbation had no effect, so the test would be meaningless"
    return same_before


@pytest.mark.parametrize("name", ["EqualWeight", "MinVarSample", "MinVarLedoitWolf", "InvVol", "RiskParity", "Momentum", "S&P500"])
def test_strategies_have_no_look_ahead(name):
    assert is_causal(synthetic_prices(), name)


def test_ensemble_has_no_look_ahead():
    assert is_causal(synthetic_prices(), "Ensemble", META)


def test_detector_catches_a_deliberately_leaky_strategy(monkeypatch):
    prices = synthetic_prices()

    def leaky(train):                        # peeks 21 days into the future of the *current* price panel
        i = prices.index.get_loc(train.index[-1])
        future = prices.iloc[min(i + REBAL, len(prices) - 1)] / prices.iloc[i] - 1
        w = pd.Series(0.0, index=prices.columns)
        w[future.idxmax()] = 1.0
        return {"EqualWeight": w}

    rng = np.random.default_rng(99)
    shocked = prices.copy()
    shocked.iloc[200:] = shocked.iloc[200:].to_numpy() * rng.uniform(0.5, 1.5, size=shocked.iloc[200:].shape)
    outs = []
    for panel in (prices, shocked):          # the leaky builder reads whichever panel is being tested
        def leaky_for(train, panel=panel):
            i = panel.index.get_loc(train.index[-1])
            fut = panel.iloc[min(i + REBAL, len(panel) - 1)] / panel.iloc[i] - 1
            w = pd.Series(0.0, index=panel.columns)
            w[fut.idxmax()] = 1.0
            return {"EqualWeight": w}
        monkeypatch.setattr(bt, "build_strategy_weights", leaky_for)
        outs.append(run(panel, "EqualWeight")[0])
    k = 200 - 1 - START
    assert not np.allclose(outs[0].iloc[:k].to_numpy(), outs[1].iloc[:k].to_numpy())   # leakage is detected


def test_benchmark_pays_the_cost_once_and_is_otherwise_buy_and_hold():
    prices = synthetic_prices()
    net, turnover = run(prices, "S&P500")
    gross = prices.pct_change().dropna()["S&P500"].iloc[START:]
    assert turnover.iloc[0] == pytest.approx(1.0) and turnover.iloc[1:].sum() == 0.0
    assert net.iloc[0] == pytest.approx(gross.iloc[0] - bt.TRANSACTION_COST)
    assert np.allclose(net.iloc[1:], gross.iloc[1:])


def test_all_strategies_share_identical_dates():
    prices = synthetic_prices()
    idx = [run(prices, n, META if n == "Ensemble" else None)[0].index for n in ("EqualWeight", "Ensemble", "S&P500")]
    assert idx[0].equals(idx[1]) and idx[1].equals(idx[2])


def test_cap_weights_enforces_a_true_cap():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = bt.cap_weights(pd.Series(rng.exponential(size=13) ** 4, index=ASSETS))
        assert w.sum() == pytest.approx(1.0) and w.max() <= bt.MAX_ASSET_WEIGHT + 1e-9 and w.min() >= 0
    with pytest.raises(ValueError):
        bt.cap_weights(pd.Series(1.0, index=ASSETS), cap=0.05)      # 13 x 5% < 100%


def test_normalize_weights_handles_bad_inputs():
    w = bt.normalize_weights(pd.Series([np.nan, np.inf, -1.0, 2.0, 2.0]))
    assert w.tolist() == [0.0, 0.0, 0.0, 0.5, 0.5]
    assert bt.normalize_weights(pd.Series([0.0, 0.0])).tolist() == [0.5, 0.5]


def test_strategy_weights_are_long_only_and_fully_invested():
    prices = synthetic_prices()
    for name, w in bt.build_strategy_weights(prices.iloc[:241]).items():
        assert w.sum() == pytest.approx(1.0, abs=1e-6) and w.min() >= -1e-9, name


def test_price_snapshot_round_trip(tmp_path, monkeypatch):
    prices = synthetic_prices(60)
    path = tmp_path / "snap.csv"
    bt.save_price_snapshot(prices, path)
    monkeypatch.setenv("PRICE_SNAPSHOT", str(path))
    loaded = bt.load_adjusted_prices()                          # no network call is made
    pd.testing.assert_frame_equal(loaded, prices.rename_axis("Date"), check_freq=False, atol=1e-9)
    bad = tmp_path / "bad.csv"
    prices.drop(columns="S&P500").to_csv(bad, index_label="Date")
    with pytest.raises(ValueError):
        bt.read_price_snapshot(bad)


@pytest.mark.slow
def test_volatility_targeting_pipeline_invariants(monkeypatch):
    import volatility_targeting_backtest as vt
    prices = synthetic_prices(900, seed=3, start="2019-06-03")
    monkeypatch.setattr(bt, "TEST_START", str(prices.index[600].date()))
    metrics, daily, exposure, weights = vt.run_volatility_targeting_comparison(prices)
    assert list(daily.columns) == ["Ensemble", "S&P500", "VolTargetedEnsemble"]
    assert exposure.between(0, vt.MAX_EXPOSURE + 1e-12).all() and np.isfinite(daily.to_numpy()).all()
    assert daily.index.equals(exposure.index) and weights.sum() == pytest.approx(1.0)
    assert metrics.loc["VolTargetedEnsemble", "TotalExposureTurnover"] > 0
