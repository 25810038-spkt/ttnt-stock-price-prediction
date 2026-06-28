"""Data Layer: tai, cap nhat va luu tru du lieu co phieu tu Yahoo Finance."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from src.config import (
    ADJUSTED_CLOSE_COLUMN,
    DATE_COLUMN,
    PRICE_COLUMNS,
    processed_data_path,
    raw_data_path,
    validate_ticker,
)


logger = logging.getLogger(__name__)


def _to_timestamp(value: date | datetime | str) -> pd.Timestamp:
    """Chuyen input ngay thanh pandas Timestamp khong timezone."""

    timestamp = pd.to_datetime(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp.normalize()


def _normalize_yfinance_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Chuan hoa DataFrame tra ve tu yfinance ve cot Date, OHLCV."""

    if data.empty:
        return data

    normalized = data.copy()
    if isinstance(normalized.columns, pd.MultiIndex):
        normalized.columns = normalized.columns.get_level_values(0)

    if DATE_COLUMN not in normalized.columns:
        normalized = normalized.reset_index()

    if "Datetime" in normalized.columns and DATE_COLUMN not in normalized.columns:
        normalized = normalized.rename(columns={"Datetime": DATE_COLUMN})

    required_columns = [DATE_COLUMN, *PRICE_COLUMNS]
    missing_columns = [column for column in required_columns if column not in normalized.columns]
    if missing_columns:
        raise ValueError(f"Du lieu Yahoo Finance thieu cot: {missing_columns}")

    selected_columns = [*required_columns]
    if ADJUSTED_CLOSE_COLUMN in normalized.columns:
        selected_columns.append(ADJUSTED_CLOSE_COLUMN)

    normalized = normalized[selected_columns].copy()
    normalized[DATE_COLUMN] = pd.to_datetime(normalized[DATE_COLUMN]).dt.tz_localize(None)
    if ADJUSTED_CLOSE_COLUMN in normalized.columns:
        normalized[ADJUSTED_CLOSE_COLUMN] = pd.to_numeric(
            normalized[ADJUSTED_CLOSE_COLUMN],
            errors="coerce",
        )
    normalized = normalized.sort_values(DATE_COLUMN).drop_duplicates(subset=[DATE_COLUMN])
    return normalized.reset_index(drop=True)


def download_stock_data(
    ticker: str,
    start_date: date | datetime | str,
    end_date: date | datetime | str,
) -> pd.DataFrame:
    """Tai du lieu gia co phieu tu Yahoo Finance thong qua yfinance."""

    valid_ticker = validate_ticker(ticker)
    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date)
    if start_ts >= end_ts:
        raise ValueError("Ngay bat dau phai nho hon ngay ket thuc.")

    # yfinance xu ly end theo kieu exclusive, nen cong them 1 ngay de lay du ngay ket thuc.
    yf_end = (end_ts + timedelta(days=1)).date().isoformat()
    logger.info("Dang tai du lieu %s tu %s den %s", valid_ticker, start_ts.date(), end_ts.date())

    try:
        import yfinance as yf

        data = yf.download(
            valid_ticker,
            start=start_ts.date().isoformat(),
            end=yf_end,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # pragma: no cover - phu thuoc ket noi mang
        logger.exception("Khong the tai du lieu tu Yahoo Finance")
        raise RuntimeError(f"Khong the tai du lieu cho {valid_ticker}: {exc}") from exc

    normalized = _normalize_yfinance_frame(data)
    if normalized.empty:
        raise ValueError(f"Yahoo Finance khong tra ve du lieu cho {valid_ticker}.")
    return normalized


def load_raw_data(ticker: str) -> pd.DataFrame:
    """Doc du lieu raw da luu tu CSV, tra ve DataFrame rong neu file chua ton tai."""

    path = raw_data_path(validate_ticker(ticker))
    if not path.exists():
        return pd.DataFrame(columns=[DATE_COLUMN, *PRICE_COLUMNS])

    try:
        data = pd.read_csv(path, parse_dates=[DATE_COLUMN])
    except Exception as exc:
        logger.exception("Khong the doc file raw %s", path)
        raise RuntimeError(f"Khong the doc file du lieu raw: {path}") from exc

    return _normalize_yfinance_frame(data)


def save_raw_data(ticker: str, data: pd.DataFrame) -> Path:
    """Luu du lieu raw vao thu muc data/raw."""

    path = raw_data_path(validate_ticker(ticker))
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = _normalize_yfinance_frame(data)
    normalized.to_csv(path, index=False)
    logger.info("Da luu du lieu raw vao %s", path)
    return path


def filter_by_date(
    data: pd.DataFrame,
    start_date: date | datetime | str,
    end_date: date | datetime | str,
) -> pd.DataFrame:
    """Loc DataFrame theo khoang ngay inclusive."""

    if data.empty:
        return data.copy()

    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date)
    mask = (data[DATE_COLUMN] >= start_ts) & (data[DATE_COLUMN] <= end_ts)
    return data.loc[mask].sort_values(DATE_COLUMN).reset_index(drop=True)


def load_or_update_stock_data(
    ticker: str,
    start_date: date | datetime | str,
    end_date: date | datetime | str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Tai moi hoac cap nhat du lieu raw, sau do tra ve du lieu trong khoang ngay."""

    valid_ticker = validate_ticker(ticker)
    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date)
    if start_ts >= end_ts:
        raise ValueError("Ngay bat dau phai nho hon ngay ket thuc.")

    existing = pd.DataFrame(columns=[DATE_COLUMN, *PRICE_COLUMNS])
    if not force_refresh:
        existing = load_raw_data(valid_ticker)

    has_required_range = False
    if not existing.empty:
        min_date = existing[DATE_COLUMN].min()
        max_date = existing[DATE_COLUMN].max()
        has_required_range = min_date <= start_ts and max_date >= end_ts

    if force_refresh or not has_required_range:
        downloaded = download_stock_data(valid_ticker, start_ts, end_ts)
        if existing.empty:
            merged = downloaded
        else:
            merged = pd.concat([existing, downloaded], ignore_index=True)
        merged = _normalize_yfinance_frame(merged)
        save_raw_data(valid_ticker, merged)
        existing = merged

    filtered = filter_by_date(existing, start_ts, end_ts)
    if filtered.empty:
        raise ValueError(f"Khong co du lieu {valid_ticker} trong khoang ngay da chon.")
    return filtered


def save_processed_data(ticker: str, data: pd.DataFrame) -> Path:
    """Luu du lieu da xu ly vao thu muc data/processed."""

    path = processed_data_path(validate_ticker(ticker))
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    logger.info("Da luu du lieu processed vao %s", path)
    return path


def data_file_exists(path: Path) -> bool:
    """Kiem tra file ton tai, tach rieng de UI de hien thi trang thai."""

    return path.exists() and path.is_file()
