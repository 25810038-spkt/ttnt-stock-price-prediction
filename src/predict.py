"""AI Model Layer: load model da train va thuc hien du doan."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    MODEL_DISPLAY_NAMES,
    MODEL_LINEAR_REGRESSION,
    MODEL_LSTM,
    MODEL_RANDOM_FOREST,
    TARGET_COLUMN,
    TARGET_DATE_COLUMN,
    lstm_metadata_path,
    model_path,
    validate_model_type,
    validate_ticker,
)
from src.evaluate import create_prediction_frame
from src.preprocessing import create_lstm_sequences


logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Ket qua du doan gia dong cua tiep theo."""

    ticker: str
    model_type: str
    display_name: str
    target_date: pd.Timestamp
    predicted_close: float
    model_path: Path


def _load_keras_model(path: Path) -> object:
    """Load Keras model theo kieu lazy import."""

    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:  # pragma: no cover - phu thuoc moi truong cai dat
        raise RuntimeError(
            "Chua cai TensorFlow/Keras. Hay chay: pip install -r requirements.txt"
        ) from exc
    return load_model(path)


def load_trained_model(ticker: str, model_type: str) -> dict[str, object]:
    """Load model artifact tu thu muc models."""

    valid_ticker = validate_ticker(ticker)
    validate_model_type(model_type)
    path = model_path(valid_ticker, model_type)
    if not path.exists():
        raise FileNotFoundError(f"Chua co model da train tai: {path}")

    if model_type == MODEL_LSTM:
        metadata_path = lstm_metadata_path(valid_ticker)
        if not metadata_path.exists():
            raise FileNotFoundError(f"Chua co metadata LSTM tai: {metadata_path}")
        metadata = joblib.load(metadata_path)
        metadata["model"] = _load_keras_model(path)
        metadata["model_path"] = path
        return metadata

    artifact = joblib.load(path)
    artifact["model_path"] = path
    return artifact


def predict_next_close(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
) -> PredictionResult:
    """Du doan gia Close cua ngay giao dich ke tiep tu dong du lieu moi nhat."""

    artifact = load_trained_model(ticker, model_type)
    data = featured_data.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)
    if data.empty:
        raise ValueError("Khong co dong feature hop le de du doan.")

    if model_type in (MODEL_LINEAR_REGRESSION, MODEL_RANDOM_FOREST):
        latest = data.iloc[[-1]]
        x_scaled = artifact["feature_scaler"].transform(latest[list(FEATURE_COLUMNS)])
        prediction = float(artifact["model"].predict(x_scaled)[0])
        target_date = pd.Timestamp(latest[TARGET_DATE_COLUMN].iloc[0])
    elif model_type == MODEL_LSTM:
        look_back_days = int(artifact["look_back_days"])
        if len(data) < look_back_days:
            raise ValueError("Du lieu khong du dai de du doan bang LSTM.")
        latest_window = data.iloc[-look_back_days:].copy()
        x_scaled = artifact["feature_scaler"].transform(latest_window[list(FEATURE_COLUMNS)])
        sequence = np.asarray(x_scaled, dtype=np.float32).reshape(
            1,
            look_back_days,
            len(FEATURE_COLUMNS),
        )
        prediction_scaled = artifact["model"].predict(sequence, verbose=0)
        prediction = float(artifact["target_scaler"].inverse_transform(prediction_scaled)[0, 0])
        target_date = pd.Timestamp(latest_window[TARGET_DATE_COLUMN].iloc[-1])
    else:
        raise ValueError(f"Model khong hop le: {model_type}")

    return PredictionResult(
        ticker=validate_ticker(ticker),
        model_type=model_type,
        display_name=MODEL_DISPLAY_NAMES[model_type],
        target_date=target_date,
        predicted_close=prediction,
        model_path=Path(artifact["model_path"]),
    )


def predict_dataframe(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
) -> pd.DataFrame:
    """Du doan tren toan bo DataFrame co target de so sanh Actual/Predicted."""

    artifact = load_trained_model(ticker, model_type)
    data = featured_data.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN]).reset_index(drop=True)
    if data.empty:
        raise ValueError("Khong co du lieu hop le de du doan hang loat.")

    if model_type in (MODEL_LINEAR_REGRESSION, MODEL_RANDOM_FOREST):
        x_scaled = artifact["feature_scaler"].transform(data[list(FEATURE_COLUMNS)])
        y_pred = artifact["model"].predict(x_scaled)
        return create_prediction_frame(data[TARGET_DATE_COLUMN], data[TARGET_COLUMN], y_pred)

    if model_type == MODEL_LSTM:
        look_back_days = int(artifact["look_back_days"])
        scaled_features = artifact["feature_scaler"].transform(data[list(FEATURE_COLUMNS)])
        scaled_target = artifact["target_scaler"].transform(data[[TARGET_COLUMN]])
        x_all, y_all, sequence_dates, _ = create_lstm_sequences(
            scaled_features,
            scaled_target.reshape(-1),
            data[TARGET_DATE_COLUMN],
            look_back_days=look_back_days,
        )
        y_pred_scaled = artifact["model"].predict(x_all, verbose=0)
        y_pred = artifact["target_scaler"].inverse_transform(y_pred_scaled).reshape(-1)
        y_true = artifact["target_scaler"].inverse_transform(y_all).reshape(-1)
        return create_prediction_frame(sequence_dates, y_true, y_pred)

    raise ValueError(f"Model khong hop le: {model_type}")

