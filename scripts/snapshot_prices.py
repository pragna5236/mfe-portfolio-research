"""Download the adjusted-close panel once and save it, so every later run can be reproduced offline.

    python scripts/snapshot_prices.py            # writes data/prices_snapshot.csv
    PRICE_SNAPSHOT=data/prices_snapshot.csv python fair_walk_forward_backtest.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fair_walk_forward_backtest import load_adjusted_prices, save_price_snapshot  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "data" / "prices_snapshot.csv"
    prices = load_adjusted_prices()
    save_price_snapshot(prices, out)
    print(f"Saved {prices.shape[0]} rows x {prices.shape[1]} assets ({prices.index[0].date()} to {prices.index[-1].date()}) to {out}")
