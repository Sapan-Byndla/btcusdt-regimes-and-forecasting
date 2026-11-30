# BTCUSDT Market Regimes and Four-Hour Forecasting

Can patterns in Bitcoin market activity improve on using the latest price as the next forecast? This eight-notebook Python project follows that question from raw spot-market candles through feature engineering, clustering, direction classification, price forecasting, and two reinforcement-learning experiments.

**Main finding.** On 653 four-hour forecasts, Lasso achieved 0.50057% mean absolute percentage error (MAPE). Simply carrying the previous close forward achieved 0.50088%. The difference amounted to 0.21 USDT in average absolute error per forecast. The historical results support a narrow conclusion: model choice made little practical difference to closing-price accuracy on this sample.

## Data

The bundled snapshot contains **19,479 observed BTCUSDT four-hour candles**, from January 1, 2018 through the candle closing November 24, 2026 at 04:00 UTC. Each row records opening time, open, high, low, close, traded volumes, trade count and taker-buy activity. ETHBTC and BNBUSDT provide shorter histories for cross-asset indicators.

Notebook 01 reconciles a Kaggle BTC history against Binance spot candles, records timestamp gaps and corrections, and appends the later Binance observations. The original download references and checksums are in `data/raw/source_manifest.json`. [Kaggle historical data](https://www.kaggle.com/datasets/novandraanugrah/bitcoin-historical-datasets-2018-2024) · [Binance public archives](https://data.binance.vision/)

## Notebook guide

| Notebook | Experiment | What to inspect |
|---|---|---|
| [01 · Candle preprocessing](notebooks/01_Candle_preprocessing.ipynb) | Reconcile sources, validate candles and align UTC timestamps | Cleaning audit, market gaps and the time each forecast target becomes known |
| [02 · Feature engineering](notebooks/02_Feature_engineering.ipynb) | Build 52 candidate indicators, including 46 BTC-only features | Formulas, warm-up periods and cross-asset coverage |
| [03 · Feature selection](notebooks/03_Feature_selection.ipynb) | Screen 2,335 feature combinations across 16,345 configurations | Correlations, selection criteria and silhouette scores |
| [04 · Regime clustering](notebooks/04_Regime_clustering.ipynb) | Compare 12 K-Means and Wasserstein clustering fits | Candle assignments, cluster medians, sample observations and scatterplots |
| [05 · Direction classification](notebooks/05_Direction_classification.ipynb) | Predict whether the next four-hour close will be higher | Confusion matrices, class probabilities and the benchmark that predicts the opposite of the last candle’s direction |
| [06 · Price prediction](notebooks/06_Price_prediction_and_evaluation.ipynb) | Convert predicted returns into four-hour closing prices | Errors in USDT and percent, previous-close baseline and later-period results |
| [07 · Fitted Q learning](notebooks/07_Reinforcement_learning.ipynb) | Estimate the value of holding BTC or cash using randomized regression trees | Entry and exit decisions, trading costs, equity, drawdown and frozen policy |
| [08 · Policy gradient](notebooks/08_Policy_gradient.ipynb) | Fit the probability of holding BTC directly from six market indicators | Expected exposure, turnover and portfolio value after costs |

## Selected results

| Experiment | Historical result | Interpretation |
|---|---|---|
| Regime discovery | Three clusters using ten indicators over trailing 18-candle windows. Silhouette was 0.2260 in the model’s feature space and 0.3569 on the two chart axes. | These scores describe separation. Next-candle forecasting requires a separate test. |
| Direction | XGBoost called 360 of 653 directions correctly (55.1%). Classic gradient boosting called 357 (54.7%). | Three calls separated the two models. Notebook 05 includes the benchmark and class-level errors. |
| Closing price | Original MAPE was 0.49981% for L1 LightGBM, 0.50057% for Lasso and 0.50088% for previous close. On the next 37 candles the respective scores were 1.09666%, 1.08707% and 1.08856%. | LightGBM’s original lead reversed. Lasso’s small advantage persisted across roughly six additional days. |
| BTC or cash | Across 4,152 intervals, 100 starting USDT ended at 65.41 for Fitted Q and buy-and-hold. Policy gradient ended at 68.18 on a geometric-average basis across possible action paths. Cash stayed at 100. | Fitted Q stayed invested. Policy gradient averaged 60.3% BTC exposure, so lower exposure during a decline could explain its smaller loss. |

## Evaluation design

The forecasting models use information available at the decision time. For example, after the 08:00–12:00 UTC candle closes, its final values can enter a forecast for the 16:00 close. Rolling indicators may use completed candles from before the test boundary. The July-fitted regime centers stay fixed during the August–November forecast comparison.

The RL experiments simulate BTC spot positions. Selling moves the portfolio to cash. Decisions take effect at an assumed next-open fill. Each purchase or sale incurs 4 basis points of fees plus 1 basis point of slippage. The combined replay carries positions across refits and charges for terminal liquidation. The two policies use different inputs, which limits conclusions about the learning algorithms themselves.

**Scope of the evidence.** The feature search used history through July 2026, which overlaps some earlier validation and RL replay periods. Multiple configurations were explored and the historical results were reviewed during development. These experiments establish historical comparisons. A stronger test would freeze the pipeline and record predictions on new candles before their outcomes are known.

## Run the project

Use Python 3.12 and a CPU environment. Keep this README at the project root alongside `requirements.txt`, `run_all.py`, `data/`, `src/`, `rl_results/` and `notebooks/`.

**If starting from the two distributed ZIP files**, extract `BTCUSDT_Project.zip` first. Extract `BTCUSDT_RL_Notebooks.zip` separately, then copy its two files from `BTCUSDT_Project/notebooks/` into the first project's `notebooks/` folder. Replace notebook 07 and add notebook 08. The original project supplies the raw data and the batch runner. Confirm that the combined folder contains the eight filenames above.

**Local Jupyter.** From the combined project directory, run the following in a fresh Python environment.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The runner discovers notebooks in filename order and saves executed copies under `work/executed/`. For interactive work, select the same environment in Jupyter and run notebooks 01–08 in order. To repeat one stage after its inputs exist, use a command such as `python run_all.py --only 08`.

**Colab and Kaggle.** Upload the combined project folder as a ZIP. Extract it into a writable location such as `/content/BTCUSDT_Project` on Colab or `/kaggle/working/BTCUSDT_Project` on Kaggle. Change into that folder with `%cd`, then run the following cells in the same runtime. Package installation may require internet access. The experiments use the bundled data offline.

```python
%pip install -r requirements.txt
```

```python
import subprocess
import sys

subprocess.run([sys.executable, "run_all.py"], check=True)
```

## Inspect the outputs

- Open **04** to look up cluster membership and see the cluster medians and example candles. The timestamp-level assignments are in `work/results/assignments.csv`.
- Open **05–06** to compare direction errors and price forecasts against their respective benchmarks.
- Open **07–08** for the equity charts. Archived Fitted Q results and frozen model files are in `rl_results/`. Notebook 08 displays its comparison directly.
- For implementation details, start with `src/indicators.py`, `src/panel_search.py`, `src/supervised.py` and `src/rl_policy.py`. The policy-gradient objective and replay are written directly in notebook 08.
