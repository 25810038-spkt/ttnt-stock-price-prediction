"""Processing Layer: lam sach, chuan hoa va chia tap du lieu."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import ADJUSTED_CLOSE_COLUMN, DATE_COLUMN, PRICE_COLUMNS


logger = logging.getLogger(__name__)


def clean_stock_data(data: pd.DataFrame) -> pd.DataFrame:
    """Lam sach du lieu raw OHLCV va xu ly gia tri thieu."""

    if data.empty:
        raise ValueError("Du lieu dau vao rong, khong the tien xu ly.")

    cleaned = data.copy()
    if DATE_COLUMN not in cleaned.columns:
        cleaned = cleaned.reset_index()

    if "Datetime" in cleaned.columns and DATE_COLUMN not in cleaned.columns:
        cleaned = cleaned.rename(columns={"Datetime": DATE_COLUMN})

    required_columns = [DATE_COLUMN, *PRICE_COLUMNS]
    missing_columns = [column for column in required_columns if column not in cleaned.columns]
    if missing_columns:
        raise ValueError(f"Du lieu thieu cot bat buoc: {missing_columns}")

    selected_columns = [*required_columns]
    if ADJUSTED_CLOSE_COLUMN in cleaned.columns:
        selected_columns.append(ADJUSTED_CLOSE_COLUMN)

    cleaned = cleaned[selected_columns].copy()
    cleaned[DATE_COLUMN] = pd.to_datetime(cleaned[DATE_COLUMN], errors="coerce").dt.tz_localize(None)
    cleaned = cleaned.dropna(subset=[DATE_COLUMN])

    for column in PRICE_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    if ADJUSTED_CLOSE_COLUMN in cleaned.columns:
        cleaned[ADJUSTED_CLOSE_COLUMN] = pd.to_numeric(
            cleaned[ADJUSTED_CLOSE_COLUMN],
            errors="coerce",
        )

    cleaned = cleaned.sort_values(DATE_COLUMN).drop_duplicates(subset=[DATE_COLUMN])

    # Chi forward-fill de khong lay thong tin tu tuong lai lap cho qua khu.
    cleaned[list(PRICE_COLUMNS)] = cleaned[list(PRICE_COLUMNS)].ffill()
    if ADJUSTED_CLOSE_COLUMN in cleaned.columns:
        cleaned[ADJUSTED_CLOSE_COLUMN] = cleaned[ADJUSTED_CLOSE_COLUMN].ffill()
    cleaned = cleaned.dropna(subset=list(PRICE_COLUMNS))
    cleaned = cleaned[cleaned["Volume"] >= 0]

    if cleaned.empty:
        raise ValueError("Du lieu sau khi lam sach bi rong.")

    logger.info("Da lam sach %s dong du lieu", len(cleaned))
    return cleaned.reset_index(drop=True)


def normalize_features(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    scaler: StandardScaler | MinMaxScaler | None = None,
) -> tuple[np.ndarray, np.ndarray, StandardScaler | MinMaxScaler]:
    """Fit scaler tren train va transform train/test de tranh ro ri du lieu."""

    feature_scaler = scaler or StandardScaler()
    x_train = feature_scaler.fit_transform(train_features)
    x_test = feature_scaler.transform(test_features)
    return x_train, x_test, feature_scaler


def normalize_train_validation_test_features(
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    test_features: pd.DataFrame,
    scaler: StandardScaler | MinMaxScaler | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler | MinMaxScaler]:
    """Fit scaler tren train va transform validation/test de tranh ro ri du lieu."""

    feature_scaler = scaler or StandardScaler()
    x_train = feature_scaler.fit_transform(train_features)
    x_validation = feature_scaler.transform(validation_features)
    x_test = feature_scaler.transform(test_features)
    return x_train, x_validation, x_test, feature_scaler


def time_series_train_test_split(
    data: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia train/test theo thoi gian, khong shuffle."""

    if not 0 < test_size < 1:
        raise ValueError("test_size phai nam trong khoang (0, 1).")
    if len(data) < 10:
        raise ValueError("Can toi thieu 10 dong du lieu de chia train/test.")

    split_index = int(len(data) * (1 - test_size))
    split_index = min(max(split_index, 1), len(data) - 1)
    train_data = data.iloc[:split_index].copy()
    test_data = data.iloc[split_index:].copy()
    return train_data, test_data


def time_series_train_validation_test_split(
    data: pd.DataFrame,
    validation_size: float = 0.1,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia train/validation/test theo thoi gian, khong shuffle."""

    if not 0 < validation_size < 1:
        raise ValueError("validation_size phai nam trong khoang (0, 1).")
    if not 0 < test_size < 1:
        raise ValueError("test_size phai nam trong khoang (0, 1).")
    if validation_size + test_size >= 0.8:
        raise ValueError("Tong validation_size va test_size qua lon, can giu du lieu train.")
    if len(data) < 30:
        raise ValueError("Can toi thieu 30 dong du lieu de chia train/validation/test.")

    train_end = int(len(data) * (1 - validation_size - test_size))
    validation_end = int(len(data) * (1 - test_size))
    train_end = min(max(train_end, 1), len(data) - 2)
    validation_end = min(max(validation_end, train_end + 1), len(data) - 1)

    train_data = data.iloc[:train_end].copy()
    validation_data = data.iloc[train_end:validation_end].copy()
    test_data = data.iloc[validation_end:].copy()
    if train_data.empty or validation_data.empty or test_data.empty:
        raise ValueError("Khong du du lieu cho train/validation/test.")
    return train_data, validation_data, test_data


def create_lstm_sequences(
    features: np.ndarray,
    target: np.ndarray,
    dates: Iterable[pd.Timestamp],
    look_back_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tao sequence 3D cho LSTM tu mang feature da scale."""

    if look_back_days <= 0:
        raise ValueError("look_back_days phai lon hon 0.")
    if len(features) != len(target):
        raise ValueError("features va target phai co cung so dong.")
    if len(features) < look_back_days + 1:
        raise ValueError("Du lieu khong du dai de tao sequence LSTM.")

    sequence_features: list[np.ndarray] = []
    sequence_targets: list[float] = []
    sequence_dates: list[pd.Timestamp] = []
    end_indices: list[int] = []
    date_values = list(dates)

    for end_index in range(look_back_days - 1, len(features)):
        start_index = end_index - look_back_days + 1
        sequence_features.append(features[start_index : end_index + 1])
        sequence_targets.append(float(target[end_index]))
        sequence_dates.append(pd.Timestamp(date_values[end_index]))
        end_indices.append(end_index)

    return (
        np.asarray(sequence_features, dtype=np.float32),
        np.asarray(sequence_targets, dtype=np.float32).reshape(-1, 1),
        np.asarray(sequence_dates),
        np.asarray(end_indices, dtype=np.int32),
    )
