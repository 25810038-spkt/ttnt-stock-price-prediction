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
    DEFAULT_VALIDATION_SIZE,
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
from src.preprocessing import (
    create_lstm_sequences,
    normalize_train_validation_test_features,
    time_series_train_validation_test_split,
)


logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Ket qua sau khi huan luyen mot model."""

    ticker: str
    model_type: str
    display_name: str
    model_path: Path
    prediction_chart_path: Path
    train_metrics: dict[str, float]
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    metrics_by_split: dict[str, dict[str, float]]
    metrics: dict[str, float]
    train_predictions: pd.DataFrame
    validation_predictions: pd.DataFrame
    predictions: pd.DataFrame
    split_sizes: dict[str, int]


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


def _build_random_forest_candidates() -> list[RandomForestRegressor]:
    """Tao tap ung vien Random Forest de chon bang validation RMSE."""

    return [
        RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            min_samples_leaf=min_samples_leaf,
        )
        for n_estimators, min_samples_leaf in (
            (150, 1),
            (200, 2),
            (300, 3),
        )
    ]


def _select_sklearn_model(
    model_type: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[LinearRegression | RandomForestRegressor, dict[str, object]]:
    """Train model sklearn va dung validation de chon cau hinh phu hop."""

    if model_type == MODEL_LINEAR_REGRESSION:
        model = LinearRegression()
        model.fit(x_train, y_train)
        return model, {"selection": "no_hyperparameter"}

    if model_type == MODEL_RANDOM_FOREST:
        best_model: RandomForestRegressor | None = None
        best_rmse = float("inf")
        best_params: dict[str, object] = {}
        for candidate in _build_random_forest_candidates():
            candidate.fit(x_train, y_train)
            validation_pred = candidate.predict(x_validation)
            validation_metrics = calculate_metrics(y_validation, validation_pred)
            rmse = float(validation_metrics["RMSE"])
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = candidate
                best_params = candidate.get_params()
        if best_model is None:
            raise ValueError("Khong the chon Random Forest bang validation.")
        return best_model, {
            "selection": "validation_rmse",
            "validation_rmse": best_rmse,
            "params": best_params,
        }

    raise ValueError(f"Model scikit-learn khong hop le: {model_type}")


def _train_sklearn_model(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
    validation_size: float,
    test_size: float,
) -> TrainingResult:
    """Huan luyen Linear Regression hoac Random Forest."""

    valid_ticker = validate_ticker(ticker)
    data = _validate_featured_data(featured_data)
    train_data, validation_data, test_data = time_series_train_validation_test_split(
        data,
        validation_size=validation_size,
        test_size=test_size,
    )

    x_train, x_validation, x_test, feature_scaler = normalize_train_validation_test_features(
        train_data[list(FEATURE_COLUMNS)],
        validation_data[list(FEATURE_COLUMNS)],
        test_data[list(FEATURE_COLUMNS)],
        scaler=StandardScaler(),
    )
    y_train = train_data[TARGET_COLUMN].to_numpy(dtype=float)
    y_validation = validation_data[TARGET_COLUMN].to_numpy(dtype=float)
    y_test = test_data[TARGET_COLUMN].to_numpy(dtype=float)

    model, selection_info = _select_sklearn_model(
        model_type,
        x_train,
        y_train,
        x_validation,
        y_validation,
    )
    y_train_pred = model.predict(x_train)
    y_validation_pred = model.predict(x_validation)
    y_test_pred = model.predict(x_test)

    train_metrics = calculate_metrics(y_train, y_train_pred)
    validation_metrics = calculate_metrics(y_validation, y_validation_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    metrics_by_split = {
        "train": train_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
    }
    train_predictions = create_prediction_frame(train_data[TARGET_DATE_COLUMN], y_train, y_train_pred)
    validation_predictions = create_prediction_frame(
        validation_data[TARGET_DATE_COLUMN],
        y_validation,
        y_validation_pred,
    )
    predictions = create_prediction_frame(test_data[TARGET_DATE_COLUMN], y_test, y_test_pred)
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
        "validation_size": validation_size,
        "test_size": test_size,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": test_metrics,
        "metrics_by_split": metrics_by_split,
        "selection_info": selection_info,
        "split_sizes": {
            "train": len(train_data),
            "validation": len(validation_data),
            "test": len(test_data),
        },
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
        train_metrics=train_metrics,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        metrics_by_split=metrics_by_split,
        metrics=test_metrics,
        train_predictions=train_predictions,
        validation_predictions=validation_predictions,
        predictions=predictions,
        split_sizes={
            "train": len(train_data),
            "validation": len(validation_data),
            "test": len(test_data),
        },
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
    validation_size: float,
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

    train_data, validation_data, test_data = time_series_train_validation_test_split(
        data,
        validation_size=validation_size,
        test_size=test_size,
    )
    train_end = len(train_data)
    validation_end = train_end + len(validation_data)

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

    train_mask = end_indices < train_end
    validation_mask = (end_indices >= train_end) & (end_indices < validation_end)
    test_mask = end_indices >= validation_end
    x_train = x_all[train_mask]
    y_train = y_all[train_mask]
    x_validation = x_all[validation_mask]
    y_validation_scaled = y_all[validation_mask]
    validation_dates = sequence_dates[validation_mask]
    x_test = x_all[test_mask]
    y_test_scaled = y_all[test_mask]
    test_dates = sequence_dates[test_mask]

    if len(x_train) == 0 or len(x_validation) == 0 or len(x_test) == 0:
        raise ValueError("Khong du du lieu train/validation/test cho LSTM.")

    _, _, _, _, _, EarlyStopping = _import_keras()
    model = _build_lstm_model(look_back_days, len(FEATURE_COLUMNS))
    callbacks = [EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]

    # Shuffle=False de giu thu tu chuoi thoi gian khi train LSTM.
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_validation, y_validation_scaled),
        shuffle=False,
        callbacks=callbacks,
        verbose=0,
    )

    y_train_pred_scaled = model.predict(x_train, verbose=0)
    y_validation_pred_scaled = model.predict(x_validation, verbose=0)
    y_pred_scaled = model.predict(x_test, verbose=0)
    y_train_pred = target_scaler.inverse_transform(y_train_pred_scaled).reshape(-1)
    y_validation_pred = target_scaler.inverse_transform(y_validation_pred_scaled).reshape(-1)
    y_pred = target_scaler.inverse_transform(y_pred_scaled).reshape(-1)
    y_train_actual = target_scaler.inverse_transform(y_train).reshape(-1)
    y_validation_actual = target_scaler.inverse_transform(y_validation_scaled).reshape(-1)
    y_test = target_scaler.inverse_transform(y_test_scaled).reshape(-1)

    train_metrics = calculate_metrics(y_train_actual, y_train_pred)
    validation_metrics = calculate_metrics(y_validation_actual, y_validation_pred)
    test_metrics = calculate_metrics(y_test, y_pred)
    metrics_by_split = {
        "train": train_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
    }
    train_predictions = create_prediction_frame(sequence_dates[train_mask], y_train_actual, y_train_pred)
    validation_predictions = create_prediction_frame(validation_dates, y_validation_actual, y_validation_pred)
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
        "validation_size": validation_size,
        "test_size": test_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": test_metrics,
        "metrics_by_split": metrics_by_split,
        "split_sizes": {
            "train": len(x_train),
            "validation": len(x_validation),
            "test": len(x_test),
        },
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
        train_metrics=train_metrics,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        metrics_by_split=metrics_by_split,
        metrics=test_metrics,
        train_predictions=train_predictions,
        validation_predictions=validation_predictions,
        predictions=predictions,
        split_sizes={
            "train": len(x_train),
            "validation": len(x_validation),
            "test": len(x_test),
        },
    )


def train_model(
    ticker: str,
    model_type: str,
    featured_data: pd.DataFrame,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    test_size: float = DEFAULT_TEST_SIZE,
    look_back_days: int = DEFAULT_LOOK_BACK_DAYS,
    epochs: int = DEFAULT_LSTM_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> TrainingResult:
    """Huan luyen mot model duoc chon va luu vao thu muc models."""

    validate_model_type(model_type)
    if model_type in (MODEL_LINEAR_REGRESSION, MODEL_RANDOM_FOREST):
        return _train_sklearn_model(
            ticker,
            model_type,
            featured_data,
            validation_size,
            test_size,
        )
    if model_type == MODEL_LSTM:
        return _train_lstm_model(
            ticker=ticker,
            featured_data=featured_data,
            validation_size=validation_size,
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
    validation_size: float = DEFAULT_VALIDATION_SIZE,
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
            validation_size=validation_size,
            test_size=test_size,
            look_back_days=look_back_days,
            epochs=epochs,
            batch_size=batch_size,
        )
    return results
