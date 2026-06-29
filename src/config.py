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
REFERENCE_DATA_DIR = DATA_DIR / "reference"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

STOCK_GROUPS: dict[str, tuple[str, ...]] = {
    "Công nghệ": ("FPT.VN", "CMG.VN", "VGI.VN"),
    "Ngân hàng": ("VCB.VN", "TCB.VN", "MBB.VN", "ACB.VN", "CTG.VN", "BID.VN", "VPB.VN"),
    "Thép - Công nghiệp": ("HPG.VN", "HSG.VN", "NKG.VN"),
    "Bán lẻ - Tiêu dùng": ("MWG.VN", "FRT.VN", "PNJ.VN", "VNM.VN"),
    "Bất động sản - Khu công nghiệp": ("KBC.VN", "IDC.VN", "KDH.VN", "NLG.VN", "VHM.VN", "VIC.VN"),
    "Năng lượng - Dầu khí": ("PVD.VN", "PVT.VN", "POW.VN", "GAS.VN"),
    "Logistics - Cảng biển": ("GMD.VN", "HAH.VN", "VSC.VN"),
    "Hóa chất - Phân bón": ("DCM.VN", "DPM.VN", "DGC.VN"),
    "Tài nguyên - Khoáng sản": ("MSR.VN",),
}
SUPPORTED_TICKERS: tuple[str, ...] = tuple(
    ticker for tickers in STOCK_GROUPS.values() for ticker in tickers
)
TICKER_LABELS: dict[str, str] = {
    "FPT.VN": "FPT - Công nghệ, AI, xuất khẩu phần mềm",
    "CMG.VN": "CMG - Chuyển đổi số, hạ tầng CNTT",
    "VGI.VN": "VGI - Hạ tầng số, viễn thông",
    "VCB.VN": "VCB - Vietcombank",
    "TCB.VN": "TCB - Techcombank",
    "MBB.VN": "MBB - MB Bank",
    "ACB.VN": "ACB - Asia Commercial Bank",
    "CTG.VN": "CTG - VietinBank",
    "BID.VN": "BID - BIDV",
    "VPB.VN": "VPB - VPBank",
    "HPG.VN": "HPG - Hòa Phát",
    "HSG.VN": "HSG - Hoa Sen",
    "NKG.VN": "NKG - Nam Kim",
    "MWG.VN": "MWG - Thế Giới Di Động",
    "FRT.VN": "FRT - FPT Retail",
    "PNJ.VN": "PNJ - Vàng bạc đá quý Phú Nhuận",
    "VNM.VN": "VNM - Vinamilk",
    "KBC.VN": "KBC - Kinh Bắc",
    "IDC.VN": "IDC - IDICO",
    "KDH.VN": "KDH - Khang Điền",
    "NLG.VN": "NLG - Nam Long",
    "VHM.VN": "VHM - Vinhomes",
    "VIC.VN": "VIC - Vingroup",
    "PVD.VN": "PVD - PV Drilling",
    "PVT.VN": "PVT - PV Trans",
    "POW.VN": "POW - PV Power",
    "GAS.VN": "GAS - PV Gas",
    "GMD.VN": "GMD - Gemadept",
    "HAH.VN": "HAH - Hải An",
    "VSC.VN": "VSC - Container Việt Nam",
    "DCM.VN": "DCM - Đạm Cà Mau",
    "DPM.VN": "DPM - Đạm Phú Mỹ",
    "DGC.VN": "DGC - Hóa chất Đức Giang",
    "MSR.VN": "MSR - Masan Resources",
}

DATE_COLUMN = "Date"
TARGET_COLUMN = "Target"
TARGET_DATE_COLUMN = "TargetDate"
ADJUSTED_CLOSE_COLUMN = "Adj Close"
PRICE_BASIS_COLUMN = "PriceBasis"
PRICE_BASIS_RAW = "raw_close"
PRICE_BASIS_ADJUSTED = "adjusted_close"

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
    MODEL_LSTM: "Long Short-Term Memory",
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
    "MA_30",
    "MA_50",
    "EMA_12",
    "EMA_26",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "Daily_Return",
    "Volatility_10",
    "High_Low_Spread",
    "Open_Close_Return",
    "Volume_Change",
)

DEFAULT_START_DATE = date(2020, 1, 1)
DEFAULT_VALIDATION_SIZE = 0.1
DEFAULT_TEST_SIZE = 0.2
DEFAULT_LOOK_BACK_DAYS = 60
DEFAULT_LSTM_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_FORECAST_HORIZON_DAYS = 5
DEFAULT_SIGNAL_THRESHOLD_PERCENT = 2.0
DEFAULT_TREND_THRESHOLD_PERCENT = 0.2
DEFAULT_CEILING_FLOOR_THRESHOLD_PERCENT = 6.8
DEFAULT_ABNORMAL_PRICE_CHANGE_PERCENT = 8.0
DEFAULT_VOLUME_SPIKE_RATIO = 3.0
DEFAULT_VOLUME_DROP_RATIO = 0.2
RANDOM_STATE = 42


@dataclass(frozen=True)
class TrainingConfig:
    """Cau hinh huan luyen co ban cho cac mo hinh."""

    validation_size: float = DEFAULT_VALIDATION_SIZE
    test_size: float = DEFAULT_TEST_SIZE
    look_back_days: int = DEFAULT_LOOK_BACK_DAYS
    lstm_epochs: int = DEFAULT_LSTM_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE


def ensure_directories() -> None:
    """Tao cac thu muc du lieu, model va bao cao neu chua ton tai."""

    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        REFERENCE_DATA_DIR,
        MODEL_DIR,
        REPORTS_DIR,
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


def ticker_storage_label(ticker: str) -> str:
    """Tra ve ten thu muc ngan gon theo ma co phieu, vi du FPT.VN -> FPT."""

    valid_ticker = validate_ticker(ticker)
    if valid_ticker.endswith(".VN"):
        return valid_ticker.removesuffix(".VN")
    return sanitize_ticker(valid_ticker)


def ticker_report_label(ticker: str) -> str:
    """Tra ve ten thu muc report ngan gon theo ma co phieu."""

    return ticker_storage_label(ticker)


def ticker_model_dir(ticker: str) -> Path:
    """Tra ve thu muc luu model rieng cua tung ma co phieu."""

    return MODEL_DIR / ticker_storage_label(ticker)


def ticker_report_dir(ticker: str) -> Path:
    """Tra ve thu muc report rieng cua tung ma co phieu."""

    return REPORTS_DIR / ticker_report_label(ticker)


def ticker_charts_dir(ticker: str) -> Path:
    """Tra ve thu muc luu bieu do cua mot ma co phieu."""

    return ticker_report_dir(ticker) / "charts"


def ticker_metrics_dir(ticker: str) -> Path:
    """Tra ve thu muc luu bang metric cua mot ma co phieu."""

    return ticker_report_dir(ticker) / "metrics"


def ticker_history_dir(ticker: str) -> Path:
    """Tra ve thu muc luu lich su du doan cua mot ma co phieu."""

    return ticker_report_dir(ticker) / "history"


def prediction_history_path(ticker: str) -> Path:
    """Tra ve duong dan file CSV lich su du doan cua mot ma co phieu."""

    return ticker_history_dir(ticker) / f"{sanitize_ticker(ticker)}_prediction_history.csv"


def prediction_comparison_path(ticker: str) -> Path:
    """Tra ve duong dan file CSV so sanh du doan voi gia thuc te."""

    return ticker_history_dir(ticker) / f"{sanitize_ticker(ticker)}_prediction_comparison.csv"


def stock_status_reference_path() -> Path:
    """Tra ve file tham chieu trang thai giao dich neu nguoi dung cung cap."""

    return REFERENCE_DATA_DIR / "stock_status.csv"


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
        return ticker_model_dir(ticker) / f"{safe_ticker}_lstm_model.h5"
    return ticker_model_dir(ticker) / f"{safe_ticker}_{model_type}.pkl"


def lstm_metadata_path(ticker: str) -> Path:
    """Tra ve duong dan luu scaler va metadata cua LSTM."""

    return ticker_model_dir(ticker) / f"{sanitize_ticker(ticker)}_lstm_metadata.pkl"


def validate_model_type(model_type: str) -> str:
    """Kiem tra loai model co duoc he thong ho tro hay khong."""

    if model_type not in MODEL_TYPES:
        supported = ", ".join(MODEL_TYPES)
        raise ValueError(f"Model '{model_type}' khong hop le. Ho tro: {supported}.")
    return model_type
