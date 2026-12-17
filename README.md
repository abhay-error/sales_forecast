<div align="center">

# 📈 Sales ARIMA Forecasting

**From raw order rows to a 30-day sales forecast: stationarity tests, automatic ARIMA order search, honest evaluation, and an interactive dashboard.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-ARIMA-4c78a8)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)

</div>

## What it does

Give it order-level data and it runs the full classical time-series workflow:

1. **Aggregate** order rows into daily net sales
2. **Stationarity check** with the Augmented Dickey-Fuller (ADF) test
3. **Difference** until the series is stationary
4. **Grid-search** ARIMA `(p, d, q)` by AIC
5. **Train** the best model and forecast the future
6. **Evaluate** on a holdout window *and* an external test file
7. **Explore** everything in a Streamlit dashboard

Net sales per row:

```text
Qty × Price × (1 − Discount / 100)
```

## Results (included sample run)

Trained on 293 days (2023-01-01 → 2023-10-20); the search selected **ARIMA(4, 0, 5)**.

| Evaluation | Observations | MAE | RMSE | sMAPE |
|---|---|---|---|---|
| Last-30-day holdout | 30 | 57,201 | 73,791 | 20.4% |
| External test file | 73 | 47,689 | 57,675 | 15.5% |

Full numbers are in [`outputs/metrics.json`](outputs/metrics.json); the sample forecasts and diagnostics are in [`outputs/`](outputs/).

## Quick start

```bash
git clone https://github.com/abhay-error/sales_forecast.git
cd sales_forecast
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Bring your data

The raw sales CSVs are not committed. Provide a CSV with these columns:

| Column | Meaning |
|---|---|
| `Date` | order date (`YYYY-MM-DD`) |
| `Qty` | units sold |
| `Price` | unit price |
| `Discount` | discount percent (0-100) |

### Run the pipeline

```bash
python arima_sales_pipeline.py \
  --train train_data.csv \
  --test test_data_for_prediction.csv \
  --forecast-days 30
```

| Flag | Default | Meaning |
|---|---|---|
| `--holdout-days` | 30 | last N training days used for evaluation |
| `--forecast-days` | 30 | future horizon |
| `--max-p / --max-q / --max-d` | 5 / 5 / 2 | search bounds |
| `--alpha` | 0.05 | ADF significance and forecast CI level |
| `--output-dir` | `outputs` | where artifacts go |

Artifacts written to `outputs/`: `stationarity_tests.csv`, `differenced_sales.csv`, `arima_grid_search.csv`, `holdout_forecast.csv`, `external_test_forecast.csv`, `future_forecast.csv`, `metrics.json`, `model_summary.txt`.

### Run the dashboard

```bash
streamlit run streamlit_app.py
```

Tabs: **Sales · Stationarity · ARIMA Search · Forecast · Evaluation**, with sidebar controls for the model search.

## Project layout

```
├── arima_sales_pipeline.py   # end-to-end pipeline + CLI
├── streamlit_app.py          # interactive dashboard
├── outputs/                  # sample run artifacts
└── requirements.txt
```

## Author

Built by [Abhay Varun S](https://github.com/abhay-error). Found it useful? A ⭐ helps others discover it.
