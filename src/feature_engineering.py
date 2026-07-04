"""Processing Layer: tao dac trung ky thuat cho mo hinh du doan."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from src.config import (
    ADJUSTED_CLOSE_COLUMN,
    DATE_COLUMN,
    FEATURE_COLUMNS,
    PRICE_BASIS_ADJUSTED,
    PRICE_BASIS_COLUMN,
    PRICE_BASIS_RAW,
    TARGET_COLUMN,
    TARGET_DATE_COLUMN,
)


logger = logging.getLogger(__name__)


def calculate_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Tinh chi bao RSI tu chuoi gia dong cua."""

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def calculate_macd(
    close: pd.Series,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Tinh MACD, duong signal va histogram."""

    ema_fast = close.ewm(span=fast_span, adjust=False).mean()
    ema_slow = close.ewm(span=slow_span, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=signal_span, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Chia hai Series va tra ve NaN khi mau so bang 0 de tranh inf."""

    safe_denominator = denominator.replace(0, np.nan)
    return numerator / safe_denominator


def apply_adjusted_prices(data: pd.DataFrame) -> pd.DataFrame:
    """Dieu chinh OHLC theo Adj Close de giam nhieu tu chia co tuc/chia tach."""

    if ADJUSTED_CLOSE_COLUMN not in data.columns:
        raise ValueError("Du lieu khong co cot Adj Close de tao gia da dieu chinh.")

    adjusted = data.copy()
    close = pd.to_numeric(adjusted["Close"], errors="coerce")
    adj_close = pd.to_numeric(adjusted[ADJUSTED_CLOSE_COLUMN], errors="coerce")
    factor = safe_divide(adj_close, close)
    factor = factor.replace([np.inf, -np.inf], np.nan).ffill().fillna(1.0)

    for column in ("Open", "High", "Low", "Close"):
        adjusted[column] = pd.to_numeric(adjusted[column], errors="coerce") * factor
    adjusted[PRICE_BASIS_COLUMN] = PRICE_BASIS_ADJUSTED
    return adjusted


def add_technical_features(data: pd.DataFrame, use_adjusted_prices: bool = False) -> pd.DataFrame:
    """Them cac feature ky thuat va target ngay giao dich ke tiep."""

    if data.empty:
        raise ValueError("Khong the tao feature tu DataFrame rong.")
    required_price_columns = [DATE_COLUMN, "Open", "High", "Low", "Close", "Volume"]
    missing_columns = [column for column in required_price_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Du lieu thieu cot de tao feature: {missing_columns}")

    source = apply_adjusted_prices(data) if use_adjusted_prices else data.copy()
    featured = source.sort_values(DATE_COLUMN).reset_index(drop=True)
    if PRICE_BASIS_COLUMN not in featured.columns:
        featured[PRICE_BASIS_COLUMN] = PRICE_BASIS_RAW

    # Moving Average theo cac cua so ngan/trung han de bat xu huong gia.
    featured["MA_5"] = featured["Close"].rolling(window=5, min_periods=5).mean()
    featured["MA_10"] = featured["Close"].rolling(window=10, min_periods=10).mean()
    featured["MA_20"] = featured["Close"].rolling(window=20, min_periods=20).mean()
    featured["MA_30"] = featured["Close"].rolling(window=30, min_periods=30).mean()
    featured["MA_50"] = featured["Close"].rolling(window=50, min_periods=50).mean()
    featured["EMA_12"] = featured["Close"].ewm(span=12, adjust=False).mean()
    featured["EMA_26"] = featured["Close"].ewm(span=26, adjust=False).mean()
    featured["RSI_14"] = calculate_rsi(featured["Close"], window=14)

    macd, macd_signal, macd_hist = calculate_macd(featured["Close"])
    featured["MACD"] = macd
    featured["MACD_Signal"] = macd_signal
    featured["MACD_Hist"] = macd_hist
    featured["Daily_Return"] = featured["Close"].pct_change()
    featured["Volatility_10"] = featured["Daily_Return"].rolling(window=10, min_periods=10).std()
    featured["High_Low_Spread"] = safe_divide(featured["High"] - featured["Low"], featured["Close"])
    featured["Open_Close_Return"] = safe_divide(featured["Close"] - featured["Open"], featured["Open"])
    featured["Volume_Change"] = featured["Volume"].pct_change()

    # Target la gia Close cua ngay giao dich ke tiep, tranh hoc truc tiep Close cung ngay.
    featured[TARGET_COLUMN] = featured["Close"].shift(-1)
    featured[TARGET_DATE_COLUMN] = featured[DATE_COLUMN].shift(-1)
    if not featured.empty:
        featured.loc[featured.index[-1], TARGET_DATE_COLUMN] = (
            pd.Timestamp(featured.loc[featured.index[-1], DATE_COLUMN]) + BDay(1)
        )

    # Chuyen inf thanh NaN de prepare_model_data loai bo truoc khi train/predict.
    featured = featured.replace([np.inf, -np.inf], np.nan)
    logger.info("Da tao dac trung ky thuat cho %s dong", len(featured))
    return featured


def prepare_model_data(
    data: pd.DataFrame,
    drop_missing_target: bool = True,
    use_adjusted_prices: bool = False,
) -> pd.DataFrame:
    """Tao tap du lieu san sang train/predict tu du lieu da lam sach."""

    featured = add_technical_features(data, use_adjusted_prices=use_adjusted_prices)
    required_columns = list(FEATURE_COLUMNS)
    if drop_missing_target:
        required_columns.append(TARGET_COLUMN)

    prepared = featured.dropna(subset=required_columns).reset_index(drop=True)
    if prepared.empty:
        raise ValueError("Du lieu sau feature engineering bi rong.")
    return prepared
