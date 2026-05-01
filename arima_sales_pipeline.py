from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


DATE_COLUMN = "Date"
SALES_COLUMN = "Sales"


@dataclass
class ArimaSearchResult:
    order: tuple[int, int, int]
    aic: float
    bic: float


def load_order_data(path: str | Path) -> pd.DataFrame:
    """Load order-level sales data and derive net sales after discount."""
    data = pd.read_csv(path, parse_dates=[DATE_COLUMN])
    required = {DATE_COLUMN, "Qty", "Price", "Discount"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data[SALES_COLUMN] = data["Qty"] * data["Price"] * (1 - data["Discount"] / 100)
    data["GrossSales"] = data["Qty"] * data["Price"]
    return data


def aggregate_daily_sales(data: pd.DataFrame, value_column: str = SALES_COLUMN) -> pd.Series:
    daily = (
        data.groupby(DATE_COLUMN, as_index=True)[value_column]
        .sum()
        .sort_index()
        .astype(float)
    )
    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_index, fill_value=0.0)
    daily.index.name = DATE_COLUMN
    daily.name = value_column
    return daily.asfreq("D")


def adf_test(series: pd.Series) -> dict[str, float | int | str]:
    cleaned = series.dropna()
    if cleaned.nunique() <= 1 or len(cleaned) < 8:
        return {
            "adf_statistic": np.nan,
            "p_value": np.nan,
            "used_lag": 0,
            "observations": len(cleaned),
            "stationary": "insufficient_variation",
            "critical_1pct": np.nan,
            "critical_5pct": np.nan,
            "critical_10pct": np.nan,
        }

    stat, p_value, used_lag, observations, critical_values, *_ = adfuller(
        cleaned,
        autolag="AIC",
    )
    return {
        "adf_statistic": float(stat),
        "p_value": float(p_value),
        "used_lag": int(used_lag),
        "observations": int(observations),
        "stationary": bool(p_value < 0.05),
        "critical_1pct": float(critical_values["1%"]),
        "critical_5pct": float(critical_values["5%"]),
        "critical_10pct": float(critical_values["10%"]),
    }


def stationarity_report(
    series: pd.Series,
    max_d: int = 2,
    alpha: float = 0.05,
) -> tuple[int, pd.DataFrame, pd.Series]:
    records = []
    differenced = series.copy()
    selected_d = max_d

    for d in range(max_d + 1):
        test = adf_test(differenced)
        test["d"] = d
        test["alpha"] = alpha
        records.append(test)
        if pd.notna(test["p_value"]) and float(test["p_value"]) < alpha:
            selected_d = d
            break
        if d < max_d:
            differenced = differenced.diff().dropna()

    report = pd.DataFrame(records)
    cols = ["d", "adf_statistic", "p_value", "stationary", "used_lag", "observations"]
    extra_cols = [c for c in report.columns if c not in cols]
    return selected_d, report[cols + extra_cols], series.diff(selected_d).dropna() if selected_d else series


def train_test_split_series(series: pd.Series, holdout_days: int) -> tuple[pd.Series, pd.Series]:
    if holdout_days < 1:
        raise ValueError("holdout_days must be at least 1")
    if len(series) <= holdout_days + 20:
        raise ValueError("Not enough daily observations for the requested holdout window")
    return series.iloc[:-holdout_days], series.iloc[-holdout_days:]


def identify_arima_order(
    series: pd.Series,
    d: int,
    p_values: Iterable[int] = range(0, 6),
    q_values: Iterable[int] = range(0, 6),
) -> tuple[ArimaSearchResult, pd.DataFrame]:
    rows: list[dict[str, float | int | str]] = []
    best: ArimaSearchResult | None = None

    for p in p_values:
        for q in q_values:
            order = (int(p), int(d), int(q))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = ARIMA(
                        series,
                        order=order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit()
                aic = float(fitted.aic)
                bic = float(fitted.bic)
                rows.append({"p": p, "d": d, "q": q, "aic": aic, "bic": bic, "status": "ok"})
                if best is None or aic < best.aic:
                    best = ArimaSearchResult(order=order, aic=aic, bic=bic)
            except Exception as exc:  # statsmodels can fail for some p/q combinations.
                rows.append({"p": p, "d": d, "q": q, "aic": np.nan, "bic": np.nan, "status": str(exc)})

    grid = pd.DataFrame(rows).sort_values(["aic", "bic"], na_position="last")
    if best is None:
        raise RuntimeError("No ARIMA model could be fitted for the configured p/d/q grid")
    return best, grid


def fit_arima(series: pd.Series, order: tuple[int, int, int]):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(
            series,
            order=order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()


def forecast_from_model(fitted_model, steps: int, alpha: float = 0.05) -> pd.DataFrame:
    forecast_result = fitted_model.get_forecast(steps=steps)
    predicted = forecast_result.predicted_mean
    confidence = forecast_result.conf_int(alpha=alpha)

    forecast = pd.DataFrame(
        {
            DATE_COLUMN: predicted.index,
            "Forecast": np.maximum(predicted.to_numpy(dtype=float), 0),
            "LowerCI": np.maximum(confidence.iloc[:, 0].to_numpy(dtype=float), 0),
            "UpperCI": np.maximum(confidence.iloc[:, 1].to_numpy(dtype=float), 0),
        }
    )
    return forecast


def evaluate_forecast(actual: pd.Series, predicted: pd.Series) -> dict[str, float | int]:
    actual_aligned, predicted_aligned = actual.align(predicted, join="inner")
    if actual_aligned.empty:
        return {"observations": 0, "mae": np.nan, "rmse": np.nan, "mape": np.nan, "smape": np.nan}

    y_true = actual_aligned.to_numpy(dtype=float)
    y_pred = predicted_aligned.to_numpy(dtype=float)
    absolute_error = np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)
    non_zero_actual = y_true != 0
    non_zero_smape = denominator != 0

    return {
        "observations": int(len(y_true)),
        "mae": float(np.mean(absolute_error)),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mape": float(np.mean(absolute_error[non_zero_actual] / np.abs(y_true[non_zero_actual])) * 100)
        if non_zero_actual.any()
        else np.nan,
        "smape": float(np.mean(2 * absolute_error[non_zero_smape] / denominator[non_zero_smape]) * 100)
        if non_zero_smape.any()
        else np.nan,
    }


def forecast_frame_to_series(forecast: pd.DataFrame) -> pd.Series:
    series = forecast.set_index(DATE_COLUMN)["Forecast"]
    series.index = pd.DatetimeIndex(series.index)
    return series.asfreq("D")


def run_pipeline(
    train_path: str | Path,
    test_path: str | Path | None = None,
    output_dir: str | Path = "outputs",
    holdout_days: int = 30,
    forecast_days: int = 30,
    max_p: int = 5,
    max_q: int = 5,
    max_d: int = 2,
    alpha: float = 0.05,
) -> dict[str, object]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_orders = load_order_data(train_path)
    daily_sales = aggregate_daily_sales(train_orders)
    daily_sales.to_frame().reset_index().to_csv(output_path / "daily_sales.csv", index=False)

    d, stationarity, differenced_sales = stationarity_report(daily_sales, max_d=max_d, alpha=alpha)
    stationarity.to_csv(output_path / "stationarity_tests.csv", index=False)
    differenced_sales.to_frame("DifferencedSales").reset_index().to_csv(
        output_path / "differenced_sales.csv",
        index=False,
    )

    best, grid = identify_arima_order(
        daily_sales,
        d=d,
        p_values=range(max_p + 1),
        q_values=range(max_q + 1),
    )
    grid.to_csv(output_path / "arima_grid_search.csv", index=False)

    train_part, holdout_part = train_test_split_series(daily_sales, holdout_days)
    holdout_d, holdout_stationarity, _ = stationarity_report(train_part, max_d=max_d, alpha=alpha)
    holdout_best, holdout_grid = identify_arima_order(
        train_part,
        d=holdout_d,
        p_values=range(max_p + 1),
        q_values=range(max_q + 1),
    )
    holdout_model = fit_arima(train_part, holdout_best.order)
    holdout_forecast = forecast_from_model(holdout_model, steps=len(holdout_part), alpha=alpha)
    holdout_predicted = forecast_frame_to_series(holdout_forecast)
    holdout_metrics = evaluate_forecast(holdout_part, holdout_predicted)
    holdout_forecast["Actual"] = holdout_part.to_numpy(dtype=float)
    holdout_forecast.to_csv(output_path / "holdout_forecast.csv", index=False)
    holdout_grid.to_csv(output_path / "holdout_arima_grid_search.csv", index=False)
    holdout_stationarity.to_csv(output_path / "holdout_stationarity_tests.csv", index=False)

    final_model = fit_arima(daily_sales, best.order)
    with open(output_path / "model_summary.txt", "w", encoding="utf-8") as model_file:
        model_file.write(final_model.summary().as_text())

    future_forecast = forecast_from_model(final_model, steps=forecast_days, alpha=alpha)
    future_forecast.to_csv(output_path / "future_forecast.csv", index=False)

    test_metrics: dict[str, float | int] | None = None
    test_forecast_rows = 0
    if test_path:
        test_orders = load_order_data(test_path)
        test_daily = aggregate_daily_sales(test_orders)
        test_daily = test_daily[test_daily.index > daily_sales.index.max()]
        if not test_daily.empty:
            horizon = int((test_daily.index.max() - daily_sales.index.max()).days)
            test_forecast = forecast_from_model(final_model, steps=horizon, alpha=alpha)
            test_predicted = forecast_frame_to_series(test_forecast)
            test_metrics = evaluate_forecast(test_daily, test_predicted)
            test_forecast = test_forecast.merge(
                test_daily.rename("Actual").reset_index(),
                on=DATE_COLUMN,
                how="inner",
            )
            test_forecast.to_csv(output_path / "external_test_forecast.csv", index=False)
            test_forecast_rows = len(test_forecast)

    metrics = {
        "sales_definition": "Qty * Price * (1 - Discount / 100)",
        "train_start": str(daily_sales.index.min().date()),
        "train_end": str(daily_sales.index.max().date()),
        "daily_observations": int(len(daily_sales)),
        "selected_d": int(d),
        "selected_order": list(best.order),
        "selected_aic": best.aic,
        "selected_bic": best.bic,
        "holdout_days": int(holdout_days),
        "holdout_selected_d": int(holdout_d),
        "holdout_selected_order": list(holdout_best.order),
        "holdout_metrics": holdout_metrics,
        "external_test_rows_evaluated": int(test_forecast_rows),
        "external_test_metrics": test_metrics,
        "forecast_days": int(forecast_days),
    }
    with open(output_path / "metrics.json", "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ARIMA sales forecasting pipeline")
    parser.add_argument("--train", default="train_data.csv", help="Path to train CSV")
    parser.add_argument("--test", default="test_data_for_prediction.csv", help="Optional path to test CSV")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated artifacts")
    parser.add_argument("--holdout-days", type=int, default=30, help="Last N train days used for evaluation")
    parser.add_argument("--forecast-days", type=int, default=30, help="Future forecast horizon")
    parser.add_argument("--max-p", type=int, default=5, help="Maximum AR lag to search")
    parser.add_argument("--max-q", type=int, default=5, help="Maximum MA lag to search")
    parser.add_argument("--max-d", type=int, default=2, help="Maximum differencing order")
    parser.add_argument("--alpha", type=float, default=0.05, help="ADF significance level and forecast CI alpha")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_path = args.test if args.test and Path(args.test).exists() else None
    metrics = run_pipeline(
        train_path=args.train,
        test_path=test_path,
        output_dir=args.output_dir,
        holdout_days=args.holdout_days,
        forecast_days=args.forecast_days,
        max_p=args.max_p,
        max_q=args.max_q,
        max_d=args.max_d,
        alpha=args.alpha,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
