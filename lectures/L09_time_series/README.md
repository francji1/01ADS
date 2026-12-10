# Lecture 09: Time series forecasting - from ARIMA to foundation models

One notebook. Day-ahead forecasts of three real Czech electricity series of increasing difficulty - **load**, **solar
generation** and the **day-ahead price** - in one honest frame (forecast issued at 12:00 for the whole next day, rolling
backtest over September–November 2026, only information available at noon - for the price this includes the already
published prices of the whole current day - and weather *forecasts* as inputs). The same
families of models on each target: naive and seasonal naive baselines; a classical regression on calendar and
temperature, MSTL/ETS and SARIMA(X) (`statsforecast`); CatBoost on lag, calendar and weather features tuned with
Optuna; the tabular foundation models TabICLv2, TabPFN v2, TabDPT and Kumo-Tabular (in-context learning, weights
that download without registration); the time series foundation models Chronos-3,
Chronos-2 (zero-shot and fine-tuned) and TimesFM-2.5. Along the way: daily/weekly/yearly rhythms, holidays and the
clock change, leakage through actual weather, a growing solar capacity, negative prices and quantile forecasts,
regime changes, and the **switch of the day-ahead market to 15-minute prices on 1 October 2025** - which model copes
when the data change and only a few weeks of new data exist. A short closing example with Bitcoin shows when the naive
forecast cannot be beaten.

**Notebook (2026/27):** [01ADS_L09_Time_Series.ipynb](01ADS_L09_Time_Series.ipynb)
<a href="https://colab.research.google.com/github/francji1/01ADS/blob/main/lectures/L09_time_series/01ADS_L09_Time_Series.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

In Colab choose *Runtime → Change runtime type → T4 GPU* and start with *Runtime → Run all*. The first cell installs
pinned versions of `statsforecast`, `chronos-forecasting`, `timesfm`, `tabicl` (and `catboost`, `optuna` if missing).
With a GPU the zero-shot foundation models run live (about 1.8 GB of downloads); without a GPU their predictions are
loaded from `outputs/`. The expensive parts (fine-tuning Chronos-2, the 15-minute experiment, TabPFN v2 / TabDPT / Kumo-Tabular,
SARIMA fits, Optuna tuning) are always loaded from `outputs/` unless `RECOMPUTE = True` (about an hour on a T4).

## Files

- `data/cz_energy_hourly.csv`: hourly data 1 January 2022 – 30 November 2026 (UTC): Czech load, solar and wind
  generation, day-ahead price (hourly mean), and weather for six Czech cities (population-weighted) - both actual
  (ERA5 reanalysis) and the forecast made 48 hours ahead of each hour (available from January 2024); radiation is
  stamped at the start of its hour.
- `data/cz_price_15min.csv`: 15-minute day-ahead prices (and load, solar) from 1 October 2025.
- `data/btc_daily.csv`: daily closing price of Bitcoin in USD, 2018–2026.
- `outputs/`: predictions computed on a GPU (foundation models, the 15-minute experiment), SARIMA results and tuned
  CatBoost hyperparameters, so that the notebook also runs on a CPU-only machine.

TabPFN v2 results: Built with PriorLabs-TabPFN (Prior Labs License, Apache 2.0 with attribution).

Sources: [Energy-Charts](https://api.energy-charts.info/) (Fraunhofer ISE; data from ENTSO-E and the exchanges,
CC BY 4.0), [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), Coinbase Exchange public market data. Downloaded on
6 December 2026.

## Materials from previous years

- 2025/26 (in the git history): [L04_Timeseries](https://github.com/francji1/01ADS/tree/3ecb99a/lectures/L04_Timeseries)
  - bike sharing demand, time-aware validation, lag features with XGBoost/CatBoost, MLP and LSTM.
