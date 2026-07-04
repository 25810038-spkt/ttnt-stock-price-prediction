"""Prediction History Layer: luu va doi chieu lich su du doan."""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from src.config import (
    DATE_COLUMN,
    MODEL_DISPLAY_NAMES,
    prediction_comparison_path,
    prediction_history_path,
    validate_ticker,
)
from src.evaluate import calculate_metrics


logger = logging.getLogger(__name__)

HISTORY_COLUMNS = [
    "ticker",
    "prediction_date",
    "current_price",
    "predicted_price",
    "target_date",
    "trend",
    "change_percent",
    "signal",
    "model_type",
    "model_name",
    "risk_level",
    "risk_notes",
]


def load_prediction_history(ticker: str) -> pd.DataFrame:
    """Doc lich su du doan da luu, tra ve DataFrame rong neu chua co."""

    path = prediction_history_path(validate_ticker(ticker))
    if not path.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    data = pd.read_csv(path, parse_dates=["prediction_date", "target_date"])
    return data.sort_values(["prediction_date", "target_date"]).reset_index(drop=True)


def append_prediction_history(
    ticker: str,
    model_type: str,
    current_price: float,
    forecast: pd.DataFrame,
    signals: pd.DataFrame,
    risk_level: str = "INFO",
    risk_notes: list[str] | None = None,
) -> pd.DataFrame:
    """Luu cac moc du doan moi vao file history cua ticker."""

    valid_ticker = validate_ticker(ticker)
    if forecast.empty:
        return load_prediction_history(valid_ticker)

    signal_by_step = {}
    if not signals.empty and "Step" in signals.columns:
        signal_by_step = signals.set_index("Step").to_dict("index")

    now = pd.Timestamp(datetime.now())
    notes = " | ".join(risk_notes or [])
    rows: list[dict[str, object]] = []
    for record in forecast.to_dict("records"):
        step = record.get("Step")
        signal_row = signal_by_step.get(step, {})
        rows.append(
            {
                "ticker": valid_ticker,
                "prediction_date": now,
                "current_price": float(current_price),
                "predicted_price": float(record["Predicted"]),
                "target_date": pd.Timestamp(record[DATE_COLUMN]),
                "trend": str(record.get("Trend", "")),
                "change_percent": float(record.get("ChangePercent", 0.0)),
                "signal": str(signal_row.get("signal", "")),
                "model_type": model_type,
                "model_name": MODEL_DISPLAY_NAMES.get(model_type, model_type),
                "risk_level": risk_level,
                "risk_notes": notes,
            }
        )

    history = load_prediction_history(valid_ticker)
    updated = pd.concat([history, pd.DataFrame(rows)], ignore_index=True)
    updated = updated.drop_duplicates(
        subset=["ticker", "prediction_date", "target_date", "model_type"],
        keep="last",
    )

    path = prediction_history_path(valid_ticker)
    path.parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(path, index=False)
    logger.info("Da luu lich su du doan vao %s", path)
    return updated.sort_values(["prediction_date", "target_date"]).reset_index(drop=True)


def compare_predictions_with_actual(ticker: str, price_data: pd.DataFrame) -> pd.DataFrame:
    """So sanh lich su du doan voi gia Close thuc te khi da co du lieu moi."""

    valid_ticker = validate_ticker(ticker)
    history = load_prediction_history(valid_ticker)
    if history.empty:
        return pd.DataFrame()

    actual = price_data[[DATE_COLUMN, "Close"]].copy()
    actual[DATE_COLUMN] = pd.to_datetime(actual[DATE_COLUMN]).dt.normalize()
    history = history.copy()
    history["target_date"] = pd.to_datetime(history["target_date"]).dt.normalize()
    comparison = history.merge(
        actual.rename(columns={DATE_COLUMN: "target_date", "Close": "actual_price"}),
        on="target_date",
        how="left",
    )
    comparison["error"] = comparison["actual_price"] - comparison["predicted_price"]
    comparison["absolute_error"] = comparison["error"].abs()
    comparison["error_percent"] = (
        comparison["error"] / comparison["actual_price"].replace(0, pd.NA) * 100
    )

    path = prediction_comparison_path(valid_ticker)
    path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(path, index=False)
    logger.info("Da luu bang so sanh du doan vao %s", path)
    return comparison.sort_values(["prediction_date", "target_date"]).reset_index(drop=True)


def summarize_prediction_history_metrics(comparison: pd.DataFrame) -> pd.DataFrame:
    """Tinh metric tong hop tu lich su du doan da co gia thuc te."""

    if comparison.empty:
        return pd.DataFrame(columns=["model_type", "model_name", "Sample Count", "MAE", "MSE", "RMSE", "R2 Score", "MAPE"])

    valid = comparison.dropna(subset=["actual_price", "predicted_price"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["model_type", "model_name", "Sample Count", "MAE", "MSE", "RMSE", "R2 Score", "MAPE"])

    rows: list[dict[str, object]] = []
    for model_type, group in valid.groupby("model_type", dropna=False):
        metrics = calculate_metrics(group["actual_price"], group["predicted_price"])
        model_name = group["model_name"].dropna().iloc[-1] if "model_name" in group and not group["model_name"].dropna().empty else str(model_type)
        rows.append(
            {
                "model_type": model_type,
                "model_name": model_name,
                "Sample Count": int(len(group)),
                **metrics,
            }
        )

    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
