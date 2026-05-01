# Sales ARIMA Forecasting

This project aggregates order rows into daily net sales and runs the ARIMA workflow:

1. Stationarity check with the Augmented Dickey-Fuller test
2. Differencing until the series is stationary
3. ARIMA parameter search over p, d, q using AIC
4. Model training and future forecasting
5. Holdout and external test-file evaluation
6. Interactive Streamlit dashboard

Net sales are calculated as:

```text
Qty * Price * (1 - Discount / 100)
```

## Run the Pipeline

```bash
source .venv/bin/activate
python arima_sales_pipeline.py \
  --train train_data.csv \
  --test test_data_for_prediction.csv \
  --forecast-days 30
```

Artifacts are written to `outputs/`, including:

- `stationarity_tests.csv`
- `differenced_sales.csv`
- `arima_grid_search.csv`
- `holdout_forecast.csv`
- `external_test_forecast.csv`
- `future_forecast.csv`
- `metrics.json`
- `model_summary.txt`

## Run the Dashboard

```bash
source .venv/bin/activate
streamlit run streamlit_app.py
```
