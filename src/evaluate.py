"""Evaluation Layer: tinh metric, lap bang so sanh va xuat bieu do."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    DATE_COLUMN,
    MODEL_DISPLAY_NAMES,
    sanitize_ticker,
    ticker_charts_dir,
    ticker_metrics_dir,
    validate_ticker,
)


logger = logging.getLogger(__name__)


def calculate_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Tinh MAE, MSE, RMSE, R2 va MAPE cho ket qua du doan."""

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(actual) != len(predicted):
        raise ValueError("y_true va y_pred phai co cung do dai.")
    if len(actual) == 0:
        raise ValueError("Khong co du lieu de tinh metric.")

    mse = mean_squared_error(actual, predicted)
    denominator = np.where(np.abs(actual) < 1e-12, np.nan, actual)
    mape_values = np.abs((actual - predicted) / denominator)
    mape = float(np.nanmean(mape_values) * 100)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2 Score": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
        "MAPE": mape,
    }


def create_prediction_frame(
    dates: Sequence[pd.Timestamp],
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> pd.DataFrame:
    """Dong goi gia thuc te va gia du doan thanh DataFrame de hien thi."""

    prediction_frame = pd.DataFrame(
        {
            DATE_COLUMN: pd.to_datetime(list(dates)),
            "Actual": np.asarray(y_true, dtype=float).reshape(-1),
            "Predicted": np.asarray(y_pred, dtype=float).reshape(-1),
        }
    )
    prediction_frame["Error"] = prediction_frame["Actual"] - prediction_frame["Predicted"]
    return prediction_frame.sort_values(DATE_COLUMN).reset_index(drop=True)


def build_evaluation_table(metrics_by_model: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    """Sinh bang danh gia de so sanh cac mo hinh tren cung bo test."""

    rows: list[dict[str, float | str]] = []
    for model_type, metrics in metrics_by_model.items():
        row: dict[str, float | str] = {
            "Model": MODEL_DISPLAY_NAMES.get(model_type, model_type),
        }
        row.update({name: float(value) for name, value in metrics.items()})
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["Model", "MAE", "MSE", "RMSE", "R2 Score", "MAPE"])

    table = pd.DataFrame(rows)
    metric_columns = ["MAE", "MSE", "RMSE", "R2 Score", "MAPE"]
    return table[["Model", *[column for column in metric_columns if column in table.columns]]]


def build_split_evaluation_table(
    metrics_by_split_by_model: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> pd.DataFrame:
    """Sinh bang metric theo Train/Validation/Test cho tung mo hinh."""

    rows: list[dict[str, float | str]] = []
    split_labels = {
        "train": "Train",
        "validation": "Validation",
        "test": "Test",
    }
    for model_type, split_metrics in metrics_by_split_by_model.items():
        for split_name in ("train", "validation", "test"):
            metrics = split_metrics.get(split_name)
            if not metrics:
                continue
            row: dict[str, float | str] = {
                "Model": MODEL_DISPLAY_NAMES.get(model_type, model_type),
                "Dataset": split_labels.get(split_name, split_name),
            }
            row.update({name: float(value) for name, value in metrics.items()})
            rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["Model", "Dataset", "MAE", "MSE", "RMSE", "R2 Score", "MAPE"])

    table = pd.DataFrame(rows)
    metric_columns = ["MAE", "MSE", "RMSE", "R2 Score", "MAPE"]
    return table[["Model", "Dataset", *[column for column in metric_columns if column in table.columns]]]


def select_best_model(
    metrics_by_model: Mapping[str, Mapping[str, float]],
    primary_metric: str = "RMSE",
) -> dict[str, str | float]:
    """Chon mo hinh tot nhat dua tren metric uu tien."""

    if not metrics_by_model:
        raise ValueError("Khong co metric de chon mo hinh tot nhat.")

    lower_is_better = {"MAE", "MSE", "RMSE", "MAPE"}
    higher_is_better = {"R2 Score"}
    if primary_metric not in lower_is_better | higher_is_better:
        raise ValueError(f"Metric '{primary_metric}' khong duoc ho tro de chon model.")

    def metric_score(item: tuple[str, Mapping[str, float]]) -> float:
        _, metrics = item
        value = float(metrics.get(primary_metric, np.nan))
        if np.isnan(value):
            return float("inf")
        return value if primary_metric in lower_is_better else -value

    best_model_type, best_metrics = min(metrics_by_model.items(), key=metric_score)
    return {
        "model_type": best_model_type,
        "display_name": MODEL_DISPLAY_NAMES.get(best_model_type, best_model_type),
        "primary_metric": primary_metric,
        "primary_value": float(best_metrics[primary_metric]),
    }


def save_metrics_report(
    ticker: str,
    metrics_by_model: Mapping[str, Mapping[str, float]],
    metrics_by_split_by_model: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
) -> Path:
    """Luu bang metric ra reports/<ticker>/metrics duoi dang CSV."""

    valid_ticker = validate_ticker(ticker)
    metrics_dir = ticker_metrics_dir(valid_ticker)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"{sanitize_ticker(valid_ticker)}_metrics.csv"
    if metrics_by_split_by_model:
        build_split_evaluation_table(metrics_by_split_by_model).to_csv(path, index=False)
    else:
        build_evaluation_table(metrics_by_model).to_csv(path, index=False)
    logger.info("Da luu bao cao metric vao %s", path)
    return path


def save_prediction_plot(
    ticker: str,
    model_type: str,
    predictions: pd.DataFrame,
) -> Path:
    """Luu bieu do Actual vs Predicted bang Matplotlib vao reports/<ticker>/charts."""

    if predictions.empty:
        raise ValueError("Khong co du lieu du doan de ve bieu do.")

    valid_ticker = validate_ticker(ticker)
    charts_dir = ticker_charts_dir(valid_ticker)
    charts_dir.mkdir(parents=True, exist_ok=True)
    safe_ticker = sanitize_ticker(valid_ticker)
    path = charts_dir / f"{safe_ticker}_{model_type}_prediction.png"

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(predictions[DATE_COLUMN], predictions["Actual"], label="Actual", linewidth=1.8)
    ax.plot(predictions[DATE_COLUMN], predictions["Predicted"], label="Predicted", linewidth=1.8)
    ax.set_title(f"{ticker} - {MODEL_DISPLAY_NAMES.get(model_type, model_type)}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)

    logger.info("Da luu bieu do du doan vao %s", path)
    return path
