"""AI Model Layer: load model da train va thuc hien du doan."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from src.config import (
    DATE_COLUMN,
    DEFAULT_FORECAST_HORIZON_DAYS,
    FEATURE_COLUMNS,
    MODEL_DISPLAY_NAMES,
    MODEL_LINEAR_REGRESSION,
    MODEL_LSTM,
    MODEL_RANDOM_FOREST,
    PRICE_COLUMNS,
    TARGET_COLUMN,
    TARGET_DATE_COLUMN,
    lstm_metadata_path,
    model_path,
    validate_model_type,
    validate_ticker,
)
from src.evaluate import create_prediction_frame
from src.feature_engineering import prepare_model_data
from src.preprocessing import create_lstm_sequences
from src.signal_generator import calculate_change_percent, predict_trend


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


def _target_date_from_latest(latest: pd.DataFrame) -> pd.Timestamp:
    """Lay ngay target tu dong feature moi nhat, fallback sang business day ke tiep."""

    if TARGET_DATE_COLUMN in latest.columns and pd.notna(latest[TARGET_DATE_COLUMN].iloc[0]):
        return pd.Timestamp(latest[TARGET_DATE_COLUMN].iloc[0])
    return pd.Timestamp(latest[DATE_COLUMN].iloc[0]) + BDay(1)


def _artifact_feature_columns(artifact: dict[str, object]) -> list[str]:
    """Lay danh sach feature ma model da dung khi train, fallback ve config hien tai."""

    columns = artifact.get("feature_columns")
    if columns:
        return [str(column) for column in columns]
    return list(FEATURE_COLUMNS)


def _predict_latest_from_artifact(
    model_type: str,
    artifact: dict[str, object],
    featured_data: pd.DataFrame,
) -> tuple[float, pd.Timestamp]:
    """Du doan gia target tu artifact da load va dong feature moi nhat."""

    feature_columns = _artifact_feature_columns(artifact)
    data = featured_data.dropna(subset=feature_columns).reset_index(drop=True)
    if data.empty:
        raise ValueError("Khong co dong feature hop le de du doan.")

    if model_type in (MODEL_LINEAR_REGRESSION, MODEL_RANDOM_FOREST):
        latest = data.iloc[[-1]]
        x_scaled = artifact["feature_scaler"].transform(latest[feature_columns])
        prediction = float(artifact["model"].predict(x_scaled)[0])
        target_date = _target_date_from_latest(latest)
        return prediction, target_date

    if model_type == MODEL_LSTM:
        look_back_days = int(artifact["look_back_days"])
        if len(data) < look_back_days:
            raise ValueError("Du lieu khong du dai de du doan bang LSTM.")
        latest_window = data.iloc[-look_back_days:].copy()
        x_scaled = artifact["feature_scaler"].transform(latest_window[feature_columns])
        sequence = np.asarray(x_scaled, dtype=np.float32).reshape(
            1,
            look_back_days,
            len(feature_columns),
        )
        prediction_scaled = artifact["model"].predict(sequence, verbose=0)
        prediction = float(artifact["target_scaler"].inverse_transform(prediction_scaled)[0, 0])
        target_date = _target_date_from_latest(latest_window.iloc[[-1]])
        return prediction, target_date

    raise ValueError(f"Model khong hop le: {model_type}")


def predict_next_close(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
) -> PredictionResult:
    """Du doan gia Close cua ngay giao dich ke tiep tu dong du lieu moi nhat."""

    artifact = load_trained_model(ticker, model_type)
    prediction, target_date = _predict_latest_from_artifact(model_type, artifact, featured_data)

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
    feature_columns = _artifact_feature_columns(artifact)
    data = featured_data.dropna(subset=[*feature_columns, TARGET_COLUMN]).reset_index(drop=True)
    if data.empty:
        raise ValueError("Khong co du lieu hop le de du doan hang loat.")

    if model_type in (MODEL_LINEAR_REGRESSION, MODEL_RANDOM_FOREST):
        x_scaled = artifact["feature_scaler"].transform(data[feature_columns])
        y_pred = artifact["model"].predict(x_scaled)
        return create_prediction_frame(data[TARGET_DATE_COLUMN], data[TARGET_COLUMN], y_pred)

    if model_type == MODEL_LSTM:
        look_back_days = int(artifact["look_back_days"])
        scaled_features = artifact["feature_scaler"].transform(data[feature_columns])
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


def _extract_price_history(featured_data: pd.DataFrame) -> pd.DataFrame:
    """Lay lai cac cot OHLCV tu DataFrame da feature engineering."""

    required_columns = [DATE_COLUMN, *PRICE_COLUMNS]
    missing_columns = [column for column in required_columns if column not in featured_data.columns]
    if missing_columns:
        raise ValueError(f"Du lieu du doan thieu cot gia: {missing_columns}")

    history = featured_data[required_columns].dropna(subset=required_columns).copy()
    history[DATE_COLUMN] = pd.to_datetime(history[DATE_COLUMN])
    history = history.sort_values(DATE_COLUMN).drop_duplicates(subset=[DATE_COLUMN])
    if history.empty:
        raise ValueError("Khong co du lieu gia hop le de du doan tuong lai.")
    return history.reset_index(drop=True)


def _build_synthetic_price_row(
    history: pd.DataFrame,
    target_date: pd.Timestamp,
    predicted_close: float,
) -> dict[str, float | pd.Timestamp]:
    """Tao dong OHLCV gia lap de co the du doan lap cho ngay tiep theo."""

    latest = history.iloc[-1]
    previous_close = float(latest["Close"])
    predicted = float(max(predicted_close, 0.0))
    rolling_volume = float(history["Volume"].tail(5).mean())
    high = max(previous_close, predicted) * 1.005
    low = min(previous_close, predicted) * 0.995

    # Gia tuong lai chua co Open/High/Low/Volume that, nen dung uoc luong bao thu
    # de tao lai feature ky thuat cho buoc forecast tiep theo.
    return {
        DATE_COLUMN: pd.Timestamp(target_date),
        "Open": previous_close,
        "High": high,
        "Low": low,
        "Close": predicted,
        "Volume": rolling_volume,
    }


def forecast_future_closes(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
    horizon_days: int = DEFAULT_FORECAST_HORIZON_DAYS,
) -> pd.DataFrame:
    """Du doan gia Close nhieu ngay toi bang cach forecast lap tung ngay."""

    validate_ticker(ticker)
    validate_model_type(model_type)
    if horizon_days <= 0:
        raise ValueError("horizon_days phai lon hon 0.")

    artifact = load_trained_model(ticker, model_type)
    history = _extract_price_history(featured_data)
    current_price = float(history["Close"].iloc[-1])
    previous_price = current_price
    rows: list[dict[str, object]] = []

    for step in range(1, horizon_days + 1):
        prepared_history = prepare_model_data(history, drop_missing_target=False)
        predicted_close, target_date = _predict_latest_from_artifact(
            model_type,
            artifact,
            prepared_history,
        )
        total_change = calculate_change_percent(current_price, predicted_close)
        step_change = calculate_change_percent(previous_price, predicted_close)
        rows.append(
            {
                "Step": step,
                DATE_COLUMN: target_date,
                "Predicted": float(predicted_close),
                "ChangePercent": float(total_change),
                "StepChangePercent": float(step_change),
                "Trend": predict_trend(current_price, predicted_close),
                "Model": MODEL_DISPLAY_NAMES[model_type],
                "ModelType": model_type,
            }
        )

        synthetic_row = _build_synthetic_price_row(history, target_date, predicted_close)
        history = pd.concat([history, pd.DataFrame([synthetic_row])], ignore_index=True)
        previous_price = float(predicted_close)

    return pd.DataFrame(rows)
