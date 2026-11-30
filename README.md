# Portfolio Research: From Minimum Variance to an Ensemble

This folder presents the project as an iterative research process: begin with a classical portfolio idea, test it, learn where the assumptions fall short, and try a broader strategy. It is an honest account of what the notebooks implement and what their saved outputs do (and do not) demonstrate. The notebooks in the project root have not been changed.

## The project in one sentence

I investigated whether a rolling minimum-variance portfolio could make a diversified global portfolio more resilient, found that the strategy's lower volatility did not translate into stronger test-period returns, and expanded the experiment to covariance shrinkage and an ensemble of portfolio construction methods.

## Story for an admissions conversation

> I started with Markowitz portfolio theory and a simple question: could diversification and minimum-variance weights reduce the swings in a portfolio of global equity indices, gold, and bond proxies? I built an efficient frontier and a rolling minimum-variance strategy. That first experiment taught me how to translate an optimization problem into code, but also made me question the quality of the estimated covariance matrix and the reliability of a backtest.
>
> I then compared sample covariance with Ledoit-Wolf shrinkage and made the minimum-variance test chronological. The strategy did have lower volatility, but its results were weak: in the aligned 2022–2026 test period, it had a negative CAGR and Sharpe, while the S&P 500 was positive on both. That was a useful correction to my initial hypothesis: minimizing estimated variance is not the same as maximizing investment performance.
>
> I next compared eight allocation methods and built a rolling ensemble. Its reported metrics looked more balanced, but investigating the methodology exposed a serious limitation: the ensemble weights were averaged from validation folds spanning the data period and then used in a backtest over that same period. So I cannot call those ensemble metrics an unbiased out-of-sample result. I then implemented a separate backtest that calibrates the ensemble only before a fixed test period, applies it to shared test dates, and charges the same transaction cost convention across strategies and the benchmark.

## What I implemented and what the saved runs showed

### 1. Markowitz baseline

Notebook: [01_markowitz_baseline.ipynb](./01_markowitz_baseline.ipynb)

**Implementation**

- Downloaded prices for 15 equity-index, gold, bond, and volatility tickers from Yahoo Finance. The notebook requests data from 2007-01-01 through 2025-12-31, then drops dates without complete data across the selected universe.
- Calculated historical returns, estimated return and covariance inputs, plotted an efficient frontier, and solved for minimum-volatility allocations under long-only and per-asset weight constraints.
- Applied rolling weights using a 240-day lookback and monthly rebalancing, then plotted the portfolio against the S&P 500.
- Added a beta illustration: the saved run estimates STI beta relative to the S&P 500 at **0.3321**; regressing the S&P 500 on itself returns approximately **1.0**.

**What I can claim:** this was a useful first implementation of portfolio optimization and rolling weights. The notebook's written conclusion says the plotted MVP outperformed the S&P 500 in that experiment, but it does not provide a clean, date-aligned numerical performance table to substantiate that claim.

**Caveat:** the efficient-frontier code mixes annualized expected returns with covariance/volatility that is not annualized on the same basis, then applies additional scaling in the plot. The plotted frontier should be treated as exploratory, not as a quantitatively validated result. The later notebook is a separate implementation and should not be presented as a like-for-like continuation of its exact backtest.

### 2. Covariance diagnosis and walk-forward MVP test

Notebook: [02_shrinkage_and_walk_forward.ipynb](./02_shrinkage_and_walk_forward.ipynb)

**Implementation**

- Used 14 assets from **2015-01-05 to 2026-11-27**: nine global equity indices, gold, the VIX index, and three Treasury ETF proxies. The cleaned price panel contains **3,097 daily observations**; the return series contains **3,096**.
- Calculated daily log returns and compared sample covariance with Ledoit-Wolf shrinkage.
- Ran a long-only rolling minimum-variance optimizer using a **240-trading-day** lookback, **5-trading-day** rebalancing, and a **7% annual target return**.
- Split the evaluation chronologically at **2021-12-31**. The test period is **2022-01-03 to 2026-11-27**, with 1,277 daily observations for both the MVP and S&P 500.

**Covariance diagnostic**

| Diagnostic | Saved result |
|---|---:|
| Ledoit-Wolf shrinkage intensity on the full return sample | 0.0038 |
| Sample covariance condition number | 18,407.6 |
| Ledoit-Wolf covariance condition number | 2,641.4 |
| Condition-number reduction | 7.0x |
| Rolling shrinkage intensity, mean / min / max | 0.0383 / 0.0134 / 0.1260 |

The condition number was lower after shrinkage, indicating a numerically better-conditioned estimate in this sample. The full-sample shrinkage intensity is small; the rolling plot shows the estimate varies over time.

**Aligned test-period results**

| Metric | Rolling MVP | S&P 500 |
|---|---:|---:|
| CAGR | **-4.14%** | **7.20%** |
| Annualized volatility | 10.99% | 17.07% |
| Sharpe ratio | -0.511 | 0.375 |
| Sortino ratio | -0.425 | 0.374 |
| Maximum drawdown | -40.73% | -27.11% |
| Win rate | 55.05% | 50.67% |

This is the most useful comparison in the project because the test-period dates and observation counts match. It shows the MVP was less volatile, but had lower returns, negative risk-adjusted performance, and a larger maximum drawdown than the benchmark. A higher percentage of positive days did not make up for the size and pattern of losses.

For context, the notebook's full-period figures are **not date-aligned**: the MVP has 2,856 observations while the S&P 500 has 3,096. The training figures also cover different lengths because the MVP needs a lookback period. Use the matched test-period row above when discussing relative results.

### 3. Eight strategies and an ensemble

Notebook: [03_multi_strategy_ensemble.ipynb](./03_multi_strategy_ensemble.ipynb)

**Implementation**

- Reused the 14-asset universe and data ending **2026-11-27**.
- Compared eight methods: equal weight, sample-covariance minimum variance, Ledoit-Wolf minimum variance, inverse volatility, risk parity, mean-variance, Black-Litterman, and momentum.
- Built an ensemble with meta-weights optimized on 63-day validation folds, then ran a rolling backtest with a 240-day lookback, 21-trading-day rebalancing, a nominal 50% per-asset weight cap, and a 0.1% transaction-cost parameter. The current constraint helper clips weights and then renormalizes them, so the 50% cap is not guaranteed after normalization and needs verification.

**Rolling ensemble output**

| Metric | Saved result |
|---|---:|
| Annual return | 4.63% |
| Annualized volatility | 6.73% |
| Sharpe ratio | 0.6727 |
| Maximum drawdown magnitude | 18.54% |
| Total turnover | 21.8255 |
| Average turnover per rebalance | 0.1593 |

The notebook reports maximum drawdown as a **positive magnitude** (`0.1854`); expressed in the usual signed drawdown convention, that is **-18.54%**. The reported Sharpe is annualized return divided by annualized volatility, without subtracting a risk-free rate.

The optimizer's saved meta-weights were:

| Component strategy | Ensemble weight |
|---|---:|
| Equal weight | 5.25% |
| Sample-covariance minimum variance | 22.89% |
| Ledoit-Wolf minimum variance | 17.54% |
| Inverse volatility | 9.10% |
| Risk parity | 6.70% |
| Mean-variance | 17.29% |
| Black-Litterman | 8.80% |
| Momentum | 12.43% |

**Static full-sample strategy comparison**

The following table is reported by the notebook for fixed weights estimated from the full price sample and evaluated on that same sample. It is an exploratory, in-sample comparison, not a fair out-of-sample ranking.

| Strategy | Annual return | Annual volatility | Sharpe | Maximum drawdown | Largest weight |
|---|---:|---:|---:|---:|---|
| Equal weight | 13.54% | 8.32% | 1.6276 | -12.69% | S&P 500 |
| Sample-covariance minimum variance | 1.71% | 2.06% | 0.8306 | -8.22% | SHY 3yr |
| Ledoit-Wolf minimum variance | 2.63% | 1.73% | 1.5215 | -6.55% | SHY 3yr |
| Inverse volatility | 5.78% | 5.41% | 1.0686 | -14.84% | SHY 3yr |
| Risk parity | 5.95% | 15.34% | 0.3875 | -35.87% | TLH 10yr |
| Mean-variance | 8.07% | 4.40% | 1.8333 | -9.64% | SHY 3yr |
| Black-Litterman | 5.53% | 3.37% | 1.6396 | -9.97% | SHY 3yr |
| Momentum | 116.95% | 122.80% | 0.9524 | -77.63% | VIX |

The momentum result is a good example of why return alone is not enough: it has very high volatility and drawdown, and its largest weight is the VIX index. The VIX index itself is not a directly investable asset, so this universe is not yet a realistic investable portfolio without replacing it with an appropriate instrument and modeling that instrument's costs and behavior.

**Critical validation caveat:** the walk-forward optimizer evaluates meta-weights on a sequence of validation folds, averages those weights across the full sequence, and then passes that one average into a rolling backtest over the full price history. Later validation folds therefore influence the weights used in earlier backtest periods. The reported ensemble result is exploratory and **not a strict out-of-sample estimate**. The static comparison above also uses full-sample estimated weights on the same full sample.

The ensemble output should not be compared directly with the Stage 2 test results: the ensemble does not report a same-period S&P 500 benchmark in its rolling metrics, uses different rebalancing and transaction-cost assumptions, and has the validation issue above.

### 4. Fair comparison with a held-out test period

Implementations: [fair_walk_forward_backtest.py](./fair_walk_forward_backtest.py) and [04_fair_walk_forward_comparison.ipynb](./04_fair_walk_forward_comparison.ipynb)

This is a separate implementation and notebook view of the same backtest. The notebook imports the script as its source of calculation logic, so the two formats stay consistent instead of duplicating the portfolio implementation. Neither changes the original experiment notebooks. They compare strategies under common dates and assumptions, and prevent test-period returns from influencing ensemble selection.

**Design**

- Downloads adjusted close prices from Yahoo Finance for the original universe, excluding `^VIX` because the volatility index itself is not directly investable. It retains the other original series to preserve the experiment's intent; equity indices are also proxies rather than executable holdings.
- Uses complete, shared price dates and the same resulting return-date index for every strategy and the S&P 500 benchmark.
- Calibrates ensemble meta-weights using only historical, 63-observation validation folds before **2022-01-03**. The resulting meta-weights are then **frozen** for the test period.
- Caps each ensemble meta-weight at 50% during pre-test calibration so a short validation sample cannot allocate the entire ensemble to one component.
- During the test period, estimates each component strategy from the preceding 240 observations, rebalances every 21 observations, and applies weights only to subsequent returns.
- Applies a genuine 50% maximum weight constraint to portfolio strategies and a 0.1% one-way transaction-cost assumption to every strategy and the benchmark. The S&P 500 is held as a buy-and-hold benchmark after its initial allocation.
- Reports CAGR, annualized volatility, Sharpe (risk-free rate assumed to be zero), maximum drawdown, observation count, and turnover. Saves the common-date daily net returns and the pre-test ensemble weights as CSV files.

**Latest saved run**

The script was run on adjusted Yahoo Finance data through **2026-11-27**. After requiring complete prices for the 13 retained assets, the common price panel covered **2015-01-05 to 2026-11-27**. The first common test return was **2022-01-04** (January 3 did not survive complete-case date alignment); each row below uses the same **1,028** test observations.

| Strategy | CAGR | Annualized volatility | Sharpe (rf=0) | Max drawdown | Total turnover |
|---|---:|---:|---:|---:|---:|
| Equal weight | 8.53% | 11.16% | 0.790 | -19.07% | 1.000 |
| Sample-covariance minimum variance | 5.06% | 4.98% | 1.016 | -11.03% | 4.689 |
| Ledoit-Wolf minimum variance | 5.50% | 5.02% | 1.091 | -11.00% | 4.227 |
| Inverse volatility | 8.16% | 8.58% | 0.958 | -15.74% | 2.268 |
| Risk parity | 7.29% | 7.57% | 0.967 | -14.87% | 2.785 |
| Mean-variance | 12.15% | 12.47% | 0.983 | -18.52% | 23.093 |
| Black-Litterman-inspired | 9.96% | 12.02% | 0.850 | -21.29% | 23.036 |
| Momentum | 7.41% | 17.54% | 0.495 | -26.99% | 23.795 |
| **Pre-test calibrated ensemble** | **6.49%** | **6.44%** | **1.008** | **-13.38%** | **3.389** |
| S&P 500 buy-and-hold | 10.91% | 18.51% | 0.652 | -25.38% | 1.000 |

The pre-test calibration used **19** validation folds from **2016-02-22 to 2021-10-15**. Its frozen weights were 40.46% sample-covariance minimum variance, 9.54% inverse volatility, and 50.00% risk parity; the other component weights were zero. The 50% cap on meta-weights prevented the optimizer from assigning the entire blend to one strategy.

**Interpretation:** on this common-date, net-of-cost proxy test, the S&P 500 had the highest CAGR. The ensemble had lower volatility and drawdown than the benchmark and a higher zero-risk-free-rate Sharpe. Ledoit-Wolf minimum variance had the lowest volatility and drawdown among the compared rows, but a much lower CAGR. The metrics show trade-offs; they do not establish that the ensemble is universally better or that its risk-adjusted result will persist.

These are historical backtest results, not live performance. Prices are adjusted closes; retained global indices are not directly tradable assets. Transaction costs are modeled as a simple fixed percentage of absolute weight turnover, without market impact, bid/ask spread variation, taxes, or financing.

**How to run**

From the `admissions_case_study` folder, either open `04_fair_walk_forward_comparison.ipynb` in Jupyter and run its cells from top to bottom, or run the script from a terminal:

```powershell
python fair_walk_forward_backtest.py
```

The script requires `yfinance`, `pandas`, `numpy`, `scipy`, and `scikit-learn`. It writes `fair_comparison_metrics.csv`, `fair_comparison_daily_returns.csv`, and `pretest_ensemble_weights.csv` to this folder.

The saved CSVs are outputs of the latest script run. Re-running can update the end date and results as Yahoo Finance data changes. This is a fixed pre-test calibration followed by a held-out period, not the same experiment as the earlier ensemble notebook. Treat the results as those of this specified proxy backtest, not as evidence of live or investable returns.

**Remaining realism caveat:** several retained inputs are indices, not tradable funds. The benchmark and strategies now share the same dates and cost convention, but this remains a proxy backtest, not a fully investable portfolio simulation. For a live-trading interpretation, replace each index with a specified tradable ETF or total-return instrument and validate dividend, trading-calendar, and execution assumptions.

### 5. Volatility-targeted ensemble

Implementation: [volatility_targeting_backtest.py](./volatility_targeting_backtest.py) and [05_volatility_targeting.ipynb](./05_volatility_targeting.ipynb)

The held-out comparison showed a useful trade-off: the fixed ensemble had a higher Sharpe and smaller drawdown than the S&P 500, but much lower volatility and CAGR. This follow-up asks whether a **pre-set 10% volatility budget** can adjust the ensemble's exposure to that risk/return profile.

- Keeps the prior fixed test period and frozen, pre-test ensemble weights.
- Estimates realized volatility from the preceding 60 daily ensemble returns and updates exposure every 21 observations; the current day's return is never used to set its own exposure.
- Caps gross exposure at 1.5x, charges a stated 5% annual borrowing rate above 1x, and charges the existing 0.1% transaction-cost assumption for changes in overlay exposure.
- Assumes uninvested cash earns 0%. This is a simplification, and index proxies, costs, and financing assumptions still prevent interpreting the result as live performance.

**Latest saved run:** the same 1,028 observations from **2022-01-04 to 2026-11-27** were used for all three rows.

| Strategy | CAGR | Annualized volatility | Sharpe (rf=0) | Max drawdown |
|---|---:|---:|---:|---:|
| Fixed ensemble | 6.49% | 6.44% | 1.008 | -13.38% |
| Volatility-targeted ensemble | 6.03% | 9.33% | 0.675 | -19.91% |
| S&P 500 buy-and-hold | 10.91% | 18.51% | 0.652 | -25.38% |

The overlay averaged **1.42x exposure** and was at its 1.5x cap for **63.2%** of test observations. It raised realized volatility, but did not raise CAGR; after the modeled financing and overlay costs, its Sharpe and drawdown were worse than the fixed ensemble. It remained less volatile and had a smaller drawdown than the S&P 500, with a slightly higher zero-rate Sharpe, but substantially lower CAGR. In this sample, the experiment demonstrates that scaling risk is not the same as creating alpha.

The method is a testable extension, **not an assumed improvement**. A fixed target does not guarantee realized volatility will equal 10%, and the 2022-onward holdout must not be used repeatedly to tune target, leverage, or lookback. The overlay turnover fee is a simplified separate charge on exposure changes, not a full execution model for trades in every underlying holding. A stronger next step is to define an investable ETF universe and pre-declare sensitivity tests on development data before using another untouched test period.

Run the notebook top-to-bottom or run:

```powershell
python volatility_targeting_backtest.py
```

It saves `volatility_targeting_metrics.csv`, `volatility_targeting_daily_returns.csv`, and `volatility_targeting_exposure.csv`.

## What I learned

1. **Optimization is not evidence.** A solver can return plausible weights even when expected returns and covariances are noisy.
2. **Lower volatility is not the same as better performance.** The MVP reduced test-period volatility but had negative CAGR and a larger maximum drawdown than the S&P 500.
3. **Covariance regularization helps numerical stability, not necessarily returns.** Ledoit-Wolf improved the condition number in this sample; this alone does not establish that the resulting portfolio is better.
4. **Backtest design is part of the model.** Warm-up periods, matched dates, training/validation separation, transaction costs, and tradability determine whether a comparison is meaningful.
5. **A broader strategy set creates new risks.** An ensemble can diversify methods, but optimizing its blend on information from the evaluation period can make results look better than a genuinely prospective test.
6. **A benchmark and investability checks matter.** Mixed indices and ETFs, a VIX index constituent, and unclear total-return/dividend treatment limit real-world interpretation.
7. **A clean test needs a boundary.** The new script freezes ensemble meta-weights before its test period and only updates asset allocations from past observations.
8. **Risk scaling is not alpha.** Targeting 10% volatility increased the ensemble's exposure and realized volatility but reduced CAGR and worsened risk-adjusted performance versus the fixed ensemble in this holdout.

## What I would do next

1. Replace the index proxies with selected investable funds and verify adjusted prices, dividend treatment, calendars, and realistic costs.
2. Add pre-declared sensitivity tests for the volatility target, lookback, leverage and financing, rebalance period, costs, and fixed test boundary without selecting a final model based on the holdout.
3. Save the input price data, run date, and environment so the reported results can be reproduced.

## Folder contents

```text
admissions_case_study/
├── README.md
├── 01_markowitz_baseline.ipynb
├── 02_shrinkage_and_walk_forward.ipynb
├── 03_multi_strategy_ensemble.ipynb
├── 04_fair_walk_forward_comparison.ipynb
├── 05_volatility_targeting.ipynb
├── fair_walk_forward_backtest.py
├── volatility_targeting_backtest.py
├── functions.py
└── quant_risk/
```

The first notebook uses the copied `functions.py` and `quant_risk/` package. Notebooks 4 and 5 use the adjacent Python scripts as their single source of calculation logic; the notebooks provide the staged explanation and plots. The baseline copy keeps the original implementation through its conclusion and omits blank cells and unrelated scratch exercises.

## Reproducing the notebooks

The notebooks download market data from Yahoo Finance and require internet access. The saved results above reflect the outputs currently stored in the notebooks; a fresh run can differ as the data provider updates prices or changes available history.

Use a Python environment with Jupyter and the libraries used by the notebooks, including `pandas`, `numpy`, `yfinance`, `scipy`, `scikit-learn`, `matplotlib`, and `seaborn`. The baseline support package also imports dependencies such as PyPortfolioOpt, Quandl, and empyrical. Open Jupyter with this folder as the working directory so the baseline notebook can import its local support files.

---

## Reproduce and test (added when this folder became its own repository)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyterlab                                  # to open the notebooks
pytest -q                                               # look-ahead, weight-cap, cost and package tests (under a minute)
```

- The repository root is the working folder the README above calls `admissions_case_study`. Run Jupyter and the scripts from here: notebooks 02 and 03 save their figures next to themselves.
- Freeze the downloaded prices once for exact reruns: `python scripts/snapshot_prices.py`, then `PRICE_SNAPSHOT=data/prices_snapshot.csv python fair_walk_forward_backtest.py`.
- `quant_risk/` is the support package imported by `functions.py` (notebook 01). It needs `empyrical-reloaded`, which provides `import empyrical`.
- `stage1_plot_fixes.py` holds corrected frontier and cumulative-return plotting code for notebook 1 (tested on synthetic data).
- `figures/` holds two charts generated from the CSVs by `scripts/make_summary_figures.py`; the portfolio website uses them.
- `tests/test_backtest.py` includes a look-ahead test: it scrambles every price after a date and checks that no earlier return changes, and it includes a deliberately leaky strategy to prove the test can fail.
