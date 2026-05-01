from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from arima_sales_pipeline import (
    DATE_COLUMN,
    SALES_COLUMN,
    aggregate_daily_sales,
    evaluate_forecast,
    fit_arima,
    forecast_frame_to_series,
    forecast_from_model,
    identify_arima_order,
    load_order_data,
    stationarity_report,
    train_test_split_series,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN = PROJECT_ROOT / "train_data.csv"
DEFAULT_TEST = PROJECT_ROOT / "test_data_for_prediction.csv"


st.set_page_config(page_title="Sales ARIMA Forecast", layout="wide")


@st.cache_data(show_spinner=False)
def cached_orders(path: str) -> pd.DataFrame:
    return load_order_data(path)


def filter_orders(data: pd.DataFrame, cities: list[str], categories: list[str]) -> pd.DataFrame:
    filtered = data.copy()
    if cities:
        filtered = filtered[filtered["City"].isin(cities)]
    if categories:
        filtered = filtered[filtered["Category"].isin(categories)]
    return filtered


def metric_card(label: str, value: str) -> None:
    st.metric(label, value)


def line_with_forecast(
    actual: pd.Series,
    forecast: pd.DataFrame,
    title: str,
    actual_name: str = "Actual",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual.index,
            y=actual.values,
            mode="lines",
            name=actual_name,
            line=dict(color="#2563eb"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast[DATE_COLUMN],
            y=forecast["Forecast"],
            mode="lines",
            name="Forecast",
            line=dict(color="#dc2626"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast[DATE_COLUMN], forecast[DATE_COLUMN].iloc[::-1]]),
            y=pd.concat([forecast["UpperCI"], forecast["LowerCI"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(220, 38, 38, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=True,
            name="Confidence interval",
        )
    )
    fig.update_layout(
        title=title,
        margin=dict(l=10, r=10, t=48, b=10),
        xaxis_title="Date",
        yaxis_title="Sales",
        legend=dict(orientation="h"),
    )
    return fig


st.title("Sales ARIMA Forecast")

with st.sidebar:
    st.header("Data")
    train_path = st.text_input("Train CSV", value=str(DEFAULT_TRAIN))
    test_path = st.text_input("Test CSV", value=str(DEFAULT_TEST))
    st.header("Model Controls")
    holdout_days = st.slider("Holdout days", min_value=7, max_value=90, value=30, step=1)
    forecast_days = st.slider("Forecast days", min_value=7, max_value=180, value=30, step=1)
    max_p = st.slider("Max p", min_value=0, max_value=8, value=5, step=1)
    max_q = st.slider("Max q", min_value=0, max_value=8, value=5, step=1)
    max_d = st.slider("Max d", min_value=0, max_value=2, value=2, step=1)
    alpha = st.select_slider("Significance / CI alpha", options=[0.01, 0.05, 0.10], value=0.05)

orders = cached_orders(train_path)

with st.sidebar:
    city_options = sorted(orders["City"].dropna().unique())
    category_options = sorted(orders["Category"].dropna().unique())
    cities = st.multiselect("Cities", options=city_options)
    categories = st.multiselect("Categories", options=category_options)

orders = filter_orders(orders, cities, categories)
daily_sales = aggregate_daily_sales(orders, SALES_COLUMN)

if len(daily_sales) <= holdout_days + 20:
    st.error("The selected filters leave too little data for this holdout window.")
    st.stop()

d, stationarity, differenced_sales = stationarity_report(daily_sales, max_d=max_d, alpha=alpha)
best, grid = identify_arima_order(
    daily_sales,
    d=d,
    p_values=range(max_p + 1),
    q_values=range(max_q + 1),
)
model = fit_arima(daily_sales, best.order)
future_forecast = forecast_from_model(model, steps=forecast_days, alpha=alpha)

train_part, holdout_part = train_test_split_series(daily_sales, holdout_days)
holdout_d, _, _ = stationarity_report(train_part, max_d=max_d, alpha=alpha)
holdout_best, _ = identify_arima_order(
    train_part,
    d=holdout_d,
    p_values=range(max_p + 1),
    q_values=range(max_q + 1),
)
holdout_model = fit_arima(train_part, holdout_best.order)
holdout_forecast = forecast_from_model(holdout_model, steps=len(holdout_part), alpha=alpha)
holdout_metrics = evaluate_forecast(holdout_part, forecast_frame_to_series(holdout_forecast))

latest_test_metrics = None
test_comparison = pd.DataFrame()
test_file = Path(test_path)
if test_file.exists():
    test_orders = cached_orders(str(test_file))
    test_orders = filter_orders(test_orders, cities, categories)
    test_daily = aggregate_daily_sales(test_orders, SALES_COLUMN)
    test_daily = test_daily[test_daily.index > daily_sales.index.max()]
    if not test_daily.empty:
        test_horizon = int((test_daily.index.max() - daily_sales.index.max()).days)
        test_forecast = forecast_from_model(model, steps=test_horizon, alpha=alpha)
        latest_test_metrics = evaluate_forecast(test_daily, forecast_frame_to_series(test_forecast))
        test_comparison = test_forecast.merge(
            test_daily.rename("Actual").reset_index(),
            on=DATE_COLUMN,
            how="inner",
        )

top_cols = st.columns(5)
with top_cols[0]:
    metric_card("Total Net Sales", f"{daily_sales.sum():,.0f}")
with top_cols[1]:
    metric_card("Daily Average", f"{daily_sales.mean():,.0f}")
with top_cols[2]:
    metric_card("ADF p-value", f"{stationarity.iloc[-1]['p_value']:.4f}")
with top_cols[3]:
    metric_card("Selected d", str(d))
with top_cols[4]:
    metric_card("ARIMA Order", f"{best.order}")

tabs = st.tabs(["Sales", "Stationarity", "ARIMA Search", "Forecast", "Evaluation"])

with tabs[0]:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily_sales.index, y=daily_sales.values, mode="lines", name="Daily sales"))
    fig.update_layout(
        title="Daily Net Sales",
        xaxis_title="Date",
        yaxis_title="Sales",
        margin=dict(l=10, r=10, t=48, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(daily_sales.rename("Sales").reset_index(), use_container_width=True)

with tabs[1]:
    st.subheader("ADF Stationarity Tests")
    st.dataframe(stationarity, use_container_width=True)
    diff_fig = go.Figure()
    diff_fig.add_trace(
        go.Scatter(
            x=differenced_sales.index,
            y=differenced_sales.values,
            mode="lines",
            name=f"Differenced sales (d={d})",
        )
    )
    diff_fig.update_layout(
        title=f"Differenced Series Used For Stationarity Check (d={d})",
        xaxis_title="Date",
        yaxis_title="Differenced sales",
        margin=dict(l=10, r=10, t=48, b=10),
    )
    st.plotly_chart(diff_fig, use_container_width=True)

with tabs[2]:
    st.subheader("AIC Grid Search")
    st.dataframe(grid, use_container_width=True)
    heatmap_data = grid.pivot(index="p", columns="q", values="aic")
    heatmap = go.Figure(
        data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale="Viridis",
            colorbar=dict(title="AIC"),
        )
    )
    heatmap.update_layout(
        title="ARIMA AIC by p and q",
        xaxis_title="q",
        yaxis_title="p",
        margin=dict(l=10, r=10, t=48, b=10),
    )
    st.plotly_chart(heatmap, use_container_width=True)

with tabs[3]:
    st.plotly_chart(
        line_with_forecast(daily_sales, future_forecast, f"{forecast_days}-Day Forecast"),
        use_container_width=True,
    )
    st.dataframe(future_forecast, use_container_width=True)

with tabs[4]:
    metric_cols = st.columns(4)
    with metric_cols[0]:
        metric_card("Holdout MAE", f"{holdout_metrics['mae']:,.0f}")
    with metric_cols[1]:
        metric_card("Holdout RMSE", f"{holdout_metrics['rmse']:,.0f}")
    with metric_cols[2]:
        metric_card("Holdout MAPE", f"{holdout_metrics['mape']:,.2f}%")
    with metric_cols[3]:
        metric_card("Holdout sMAPE", f"{holdout_metrics['smape']:,.2f}%")

    holdout_chart_data = holdout_forecast.copy()
    holdout_chart_data["Actual"] = holdout_part.values
    st.plotly_chart(
        line_with_forecast(holdout_part, holdout_forecast, "Holdout Forecast vs Actual"),
        use_container_width=True,
    )
    st.dataframe(holdout_chart_data, use_container_width=True)

    if latest_test_metrics and not test_comparison.empty:
        st.subheader("External Test File Evaluation")
        test_cols = st.columns(4)
        with test_cols[0]:
            metric_card("Test MAE", f"{latest_test_metrics['mae']:,.0f}")
        with test_cols[1]:
            metric_card("Test RMSE", f"{latest_test_metrics['rmse']:,.0f}")
        with test_cols[2]:
            metric_card("Test MAPE", f"{latest_test_metrics['mape']:,.2f}%")
        with test_cols[3]:
            metric_card("Test sMAPE", f"{latest_test_metrics['smape']:,.2f}%")

        comparison_fig = go.Figure()
        comparison_fig.add_trace(
            go.Scatter(
                x=test_comparison[DATE_COLUMN],
                y=test_comparison["Actual"],
                mode="lines",
                name="Test actual",
            )
        )
        comparison_fig.add_trace(
            go.Scatter(
                x=test_comparison[DATE_COLUMN],
                y=test_comparison["Forecast"],
                mode="lines",
                name="Forecast",
            )
        )
        comparison_fig.update_layout(
            title="External Test Forecast vs Actual",
            xaxis_title="Date",
            yaxis_title="Sales",
            margin=dict(l=10, r=10, t=48, b=10),
        )
        st.plotly_chart(comparison_fig, use_container_width=True)
        st.dataframe(test_comparison, use_container_width=True)
