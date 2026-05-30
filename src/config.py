"""Cau hinh dung chung cho he thong du doan gia co phieu."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

SUPPORTED_TICKERS: tuple[str, ...] = ("FPT.VN", "HPG.VN", "VNM.VN")

DATE_COLUMN = "Date"
TARGET_COLUMN = "Target"
TARGET_DATE_COLUMN = "TargetDate"

MODEL_LINEAR_REGRESSION = "linear_regression"
MODEL_RANDOM_FOREST = "random_forest"
MODEL_LSTM = "lstm"
MODEL_TYPES: tuple[str, ...] = (
    MODEL_LINEAR_REGRESSION,
    MODEL_RANDOM_FOREST,
    MODEL_LSTM,
)
MODEL_DISPLAY_NAMES: dict[str, str] = {
    MODEL_LINEAR_REGRESSION: "Linear Regression",
    MODEL_RANDOM_FOREST: "Random Forest Regressor",
    MODEL_LSTM: "LSTM",
}

PRICE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")
FEATURE_COLUMNS: tuple[str, ...] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "MA_5",
    "MA_10",
    "MA_20",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "Daily_Return",
)

DEFAULT_START_DATE = date(2020, 1, 1)
DEFAULT_TEST_SIZE = 0.2
DEFAULT_LOOK_BACK_DAYS = 60
DEFAULT_LSTM_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
RANDOM_STATE = 42


@dataclass(frozen=True)
class TrainingConfig:
    """Cau hinh huan luyen co ban cho cac mo hinh."""

    test_size: float = DEFAULT_TEST_SIZE
    look_back_days: int = DEFAULT_LOOK_BACK_DAYS
    lstm_epochs: int = DEFAULT_LSTM_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE


def ensure_directories() -> None:
    """Tao cac thu muc du lieu, model va bao cao neu chua ton tai."""

    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        CHARTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def configure_logging(level: int = logging.INFO) -> None:
    """Thiet lap logging co ban cho ung dung."""

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def sanitize_ticker(ticker: str) -> str:
    """Chuyen ma co phieu thanh ten file an toan."""

    return ticker.upper().replace(".", "_").replace("-", "_")


def validate_ticker(ticker: str) -> str:
    """Kiem tra ma co phieu co nam trong danh sach ho tro hay khong."""

    normalized = ticker.upper()
    if normalized not in SUPPORTED_TICKERS:
        supported = ", ".join(SUPPORTED_TICKERS)
        raise ValueError(f"Ma co phieu '{ticker}' chua duoc ho tro. Ho tro: {supported}.")
    return normalized


def raw_data_path(ticker: str) -> Path:
    """Tra ve duong dan file CSV du lieu raw cua mot ma co phieu."""

    return RAW_DATA_DIR / f"{sanitize_ticker(ticker)}.csv"


def processed_data_path(ticker: str) -> Path:
    """Tra ve duong dan file CSV du lieu da xu ly cua mot ma co phieu."""

    return PROCESSED_DATA_DIR / f"{sanitize_ticker(ticker)}_processed.csv"


def model_path(ticker: str, model_type: str) -> Path:
    """Tra ve duong dan luu model theo tung ma co phieu va loai model."""

    validate_model_type(model_type)
    safe_ticker = sanitize_ticker(ticker)
    if model_type == MODEL_LSTM:
        return MODEL_DIR / f"{safe_ticker}_lstm_model.h5"
    return MODEL_DIR / f"{safe_ticker}_{model_type}.pkl"


def lstm_metadata_path(ticker: str) -> Path:
    """Tra ve duong dan luu scaler va metadata cua LSTM."""

    return MODEL_DIR / f"{sanitize_ticker(ticker)}_lstm_metadata.pkl"


def validate_model_type(model_type: str) -> str:
    """Kiem tra loai model co duoc he thong ho tro hay khong."""

    if model_type not in MODEL_TYPES:
        supported = ", ".join(MODEL_TYPES)
        raise ValueError(f"Model '{model_type}' khong hop le. Ho tro: {supported}.")
    return model_type

