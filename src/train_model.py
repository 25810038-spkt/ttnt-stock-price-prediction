"""AI Model Layer: huan luyen Linear Regression, Random Forest va LSTM."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LOOK_BACK_DAYS,
    DEFAULT_LSTM_EPOCHS,
    DEFAULT_TEST_SIZE,
    FEATURE_COLUMNS,
    MODEL_DISPLAY_NAMES,
    MODEL_LINEAR_REGRESSION,
    MODEL_LSTM,
    MODEL_RANDOM_FOREST,
    MODEL_TYPES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_DATE_COLUMN,
    lstm_metadata_path,
    model_path,
    validate_model_type,
    validate_ticker,
)
from src.evaluate import calculate_metrics, create_prediction_frame, save_prediction_plot
from src.preprocessing import create_lstm_sequences, normalize_features, time_series_train_test_split


logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Ket qua sau khi huan luyen mot model."""

    ticker: str
    model_type: str
    display_name: str
    model_path: Path
    prediction_chart_path: Path
    metrics: dict[str, float]
    predictions: pd.DataFrame


def _validate_featured_data(featured_data: pd.DataFrame) -> pd.DataFrame:
    """Kiem tra tap du lieu da co day du feature va target can thiet."""

    required_columns = [*FEATURE_COLUMNS, TARGET_COLUMN, TARGET_DATE_COLUMN]
    missing_columns = [column for column in required_columns if column not in featured_data.columns]
    if missing_columns:
        raise ValueError(f"Du lieu train thieu cot: {missing_columns}")

    data = featured_data.dropna(subset=required_columns).reset_index(drop=True)
    if len(data) < 30:
        raise ValueError("Can toi thieu 30 dong du lieu sau feature engineering de train model.")
    return data


def _build_sklearn_model(model_type: str) -> LinearRegression | RandomForestRegressor:
    """Khoi tao model scikit-learn theo loai duoc chon."""

    if model_type == MODEL_LINEAR_REGRESSION:
        return LinearRegression()
    if model_type == MODEL_RANDOM_FOREST:
        return RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    raise ValueError(f"Model scikit-learn khong hop le: {model_type}")


def _train_sklearn_model(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
    test_size: float,
) -> TrainingResult:
    """Huan luyen Linear Regression hoac Random Forest."""

    valid_ticker = validate_ticker(ticker)
    data = _validate_featured_data(featured_data)
    train_data, test_data = time_series_train_test_split(data, test_size=test_size)

    x_train, x_test, feature_scaler = normalize_features(
        train_data[list(FEATURE_COLUMNS)],
        test_data[list(FEATURE_COLUMNS)],
        scaler=StandardScaler(),
    )
    y_train = train_data[TARGET_COLUMN].to_numpy(dtype=float)
    y_test = test_data[TARGET_COLUMN].to_numpy(dtype=float)

    model = _build_sklearn_model(model_type)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    metrics = calculate_metrics(y_test, y_pred)
    predictions = create_prediction_frame(test_data[TARGET_DATE_COLUMN], y_test, y_pred)
    path = model_path(valid_ticker, model_type)
    path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "ticker": valid_ticker,
        "model_type": model_type,
        "display_name": MODEL_DISPLAY_NAMES[model_type],
        "model": model,
        "feature_scaler": feature_scaler,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "target_date_column": TARGET_DATE_COLUMN,
        "test_size": test_size,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
    }
    joblib.dump(artifact, path)
    prediction_chart_path = save_prediction_plot(valid_ticker, model_type, predictions)

    logger.info("Da huan luyen %s cho %s, model luu tai %s", model_type, valid_ticker, path)
    return TrainingResult(
        ticker=valid_ticker,
        model_type=model_type,
        display_name=MODEL_DISPLAY_NAMES[model_type],
        model_path=path,
        prediction_chart_path=prediction_chart_path,
        metrics=metrics,
        predictions=predictions,
    )


def _import_keras() -> tuple[object, object, object, object, object]:
    """Import TensorFlow/Keras theo kieu lazy de module van import duoc khi chua cai TF."""

    try:
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
        from tensorflow.keras.models import Sequential
    except ImportError as exc:  # pragma: no cover - phu thuoc moi truong cai dat
        raise RuntimeError(
            "Chua cai TensorFlow/Keras. Hay chay: pip install -r requirements.txt"
        ) from exc
    return Sequential, Input, LSTM, Dropout, Dense, EarlyStopping


def _build_lstm_model(look_back_days: int, feature_count: int) -> object:
    """Xay dung kien truc LSTM theo tai lieu: LSTM -> Dropout -> Dense(25) -> Dense(1)."""

    Sequential, Input, LSTM, Dropout, Dense, _ = _import_keras()
    model = Sequential(
        [
            Input(shape=(look_back_days, feature_count)),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(25, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def _train_lstm_model(
    ticker: str,
    featured_data: pd.DataFrame,
    test_size: float,
    look_back_days: int,
    epochs: int,
    batch_size: int,
) -> TrainingResult:
    """Huan luyen model LSTM tren sequence chuoi thoi gian."""

    valid_ticker = validate_ticker(ticker)
    data = _validate_featured_data(featured_data)
    if look_back_days < 2:
        raise ValueError("look_back_days phai tu 2 tro len.")
    if len(data) <= look_back_days + 5:
        raise ValueError("Du lieu khong du dai de train LSTM voi look_back hien tai.")

    split_index = int(len(data) * (1 - test_size))
    split_index = min(max(split_index, look_back_days), len(data) - 1)
    train_data = data.iloc[:split_index].copy()

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(train_data[list(FEATURE_COLUMNS)])
    target_scaler.fit(train_data[[TARGET_COLUMN]])

    scaled_features = feature_scaler.transform(data[list(FEATURE_COLUMNS)])
    scaled_target = target_scaler.transform(data[[TARGET_COLUMN]])
    x_all, y_all, sequence_dates, end_indices = create_lstm_sequences(
        scaled_features,
        scaled_target.reshape(-1),
        data[TARGET_DATE_COLUMN],
        look_back_days=look_back_days,
    )

    train_mask = end_indices < split_index
    test_mask = end_indices >= split_index
    x_train = x_all[train_mask]
    y_train = y_all[train_mask]
    x_test = x_all[test_mask]
    y_test_scaled = y_all[test_mask]
    test_dates = sequence_dates[test_mask]

    if len(x_train) == 0 or len(x_test) == 0:
        raise ValueError("Khong du du lieu train/test cho LSTM.")

    _, _, _, _, _, EarlyStopping = _import_keras()
    model = _build_lstm_model(look_back_days, len(FEATURE_COLUMNS))
    callbacks = []
    validation_split = 0.1 if len(x_train) >= 30 else 0.0
    if validation_split:
        callbacks.append(EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True))

    # Shuffle=False de giu thu tu chuoi thoi gian khi train LSTM.
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        shuffle=False,
        callbacks=callbacks,
        verbose=0,
    )

    y_pred_scaled = model.predict(x_test, verbose=0)
    y_pred = target_scaler.inverse_transform(y_pred_scaled).reshape(-1)
    y_test = target_scaler.inverse_transform(y_test_scaled).reshape(-1)

    metrics = calculate_metrics(y_test, y_pred)
    predictions = create_prediction_frame(test_dates, y_test, y_pred)
    path = model_path(valid_ticker, MODEL_LSTM)
    metadata_path = lstm_metadata_path(valid_ticker)
    path.parent.mkdir(parents=True, exist_ok=True)

    model.save(path)
    metadata = {
        "ticker": valid_ticker,
        "model_type": MODEL_LSTM,
        "display_name": MODEL_DISPLAY_NAMES[MODEL_LSTM],
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "target_date_column": TARGET_DATE_COLUMN,
        "look_back_days": look_back_days,
        "test_size": test_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
    }
    joblib.dump(metadata, metadata_path)
    prediction_chart_path = save_prediction_plot(valid_ticker, MODEL_LSTM, predictions)

    logger.info("Da huan luyen LSTM cho %s, model luu tai %s", valid_ticker, path)
    return TrainingResult(
        ticker=valid_ticker,
        model_type=MODEL_LSTM,
        display_name=MODEL_DISPLAY_NAMES[MODEL_LSTM],
        model_path=path,
        prediction_chart_path=prediction_chart_path,
        metrics=metrics,
        predictions=predictions,
    )


def train_model(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    look_back_days: int = DEFAULT_LOOK_BACK_DAYS,
    epochs: int = DEFAULT_LSTM_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> TrainingResult:
    """Huan luyen mot model duoc chon va luu vao thu muc models."""

    validate_model_type(model_type)
    if model_type in (MODEL_LINEAR_REGRESSION, MODEL_RANDOM_FOREST):
        return _train_sklearn_model(ticker, model_type, featured_data, test_size)
    if model_type == MODEL_LSTM:
        return _train_lstm_model(
            ticker=ticker,
            featured_data=featured_data,
            test_size=test_size,
            look_back_days=look_back_days,
            epochs=epochs,
            batch_size=batch_size,
        )
    raise ValueError(f"Model khong hop le: {model_type}")


def train_multiple_models(
    ticker: str,
    featured_data: pd.DataFrame,
    model_types: tuple[str, ...] = MODEL_TYPES,
    test_size: float = DEFAULT_TEST_SIZE,
    look_back_days: int = DEFAULT_LOOK_BACK_DAYS,
    epochs: int = DEFAULT_LSTM_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, TrainingResult]:
    """Huan luyen nhieu model tren cung mot bo du lieu de so sanh cong bang."""

    results: dict[str, TrainingResult] = {}
    for model_type in model_types:
        results[model_type] = train_model(
            ticker=ticker,
            model_type=model_type,
            featured_data=featured_data,
            test_size=test_size,
            look_back_days=look_back_days,
            epochs=epochs,
            batch_size=batch_size,
        )
    return results
