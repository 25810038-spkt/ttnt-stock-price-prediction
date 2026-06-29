"""Risk Analysis Layer: kiem tra trang thai va bat thuong cua co phieu."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.config import (
    ADJUSTED_CLOSE_COLUMN,
    DATE_COLUMN,
    DEFAULT_ABNORMAL_PRICE_CHANGE_PERCENT,
    DEFAULT_CEILING_FLOOR_THRESHOLD_PERCENT,
    DEFAULT_VOLUME_DROP_RATIO,
    DEFAULT_VOLUME_SPIKE_RATIO,
    stock_status_reference_path,
    validate_ticker,
)


logger = logging.getLogger(__name__)

SEVERITY_INFO = "INFO"
SEVERITY_LOW = "LOW"
SEVERITY_MEDIUM = "MEDIUM"
SEVERITY_HIGH = "HIGH"
STATUS_COLUMNS = ("ticker", "status", "reason", "severity", "source", "updated_at")
RISK_STATUS_KEYWORDS = (
    "canh bao",
    "cảnh báo",
    "kiem soat",
    "kiểm soát",
    "han che",
    "hạn chế",
    "dinh chi",
    "đình chỉ",
    "huy niem yet",
    "hủy niêm yết",
    "huy niem yết",
)


@dataclass(frozen=True)
class RiskSummary:
    """Tong hop muc do rui ro de hien thi va dua vao signal."""

    level: str
    score: int
    notes: list[str]


def _severity_score(severity: str) -> int:
    """Quy doi severity thanh diem de tong hop."""

    return {
        SEVERITY_INFO: 0,
        SEVERITY_LOW: 1,
        SEVERITY_MEDIUM: 2,
        SEVERITY_HIGH: 3,
    }.get(severity, 0)


def _risk_level_from_score(score: int) -> str:
    """Quy doi diem rui ro thanh nhan LOW/MEDIUM/HIGH."""

    if score >= 3:
        return SEVERITY_HIGH
    if score == 2:
        return SEVERITY_MEDIUM
    if score == 1:
        return SEVERITY_LOW
    return SEVERITY_INFO


def summarize_risk_alerts(alerts: pd.DataFrame) -> RiskSummary:
    """Tong hop cac canh bao thanh muc rui ro chung."""

    if alerts.empty or "Severity" not in alerts.columns:
        return RiskSummary(level=SEVERITY_INFO, score=0, notes=[])

    scores = alerts["Severity"].map(_severity_score).fillna(0).astype(int)
    max_score = int(scores.max()) if not scores.empty else 0
    important_alerts = alerts.sort_values("Severity", ascending=False).head(5)
    notes = important_alerts["Message"].astype(str).tolist() if "Message" in alerts.columns else []
    return RiskSummary(level=_risk_level_from_score(max_score), score=max_score, notes=notes)


def load_reference_stock_status() -> pd.DataFrame:
    """Doc file trang thai co phieu chinh thuc/nhap tay neu duoc cau hinh."""

    path = stock_status_reference_path()
    if not path.exists():
        return pd.DataFrame(columns=STATUS_COLUMNS)

    try:
        data = pd.read_csv(path)
    except Exception as exc:
        logger.exception("Khong the doc file trang thai co phieu %s", path)
        raise RuntimeError(f"Khong the doc file trang thai co phieu: {path}") from exc

    for column in STATUS_COLUMNS:
        if column not in data.columns:
            data[column] = ""
    data["ticker"] = data["ticker"].astype(str).str.upper().str.strip()
    data["severity"] = data["severity"].astype(str).str.upper().str.strip()
    return data[list(STATUS_COLUMNS)]


def detect_reference_stock_status(ticker: str) -> pd.DataFrame:
    """Kiem tra trang thai canh bao/kiem soat tu file tham chieu neu co."""

    valid_ticker = validate_ticker(ticker)
    reference = load_reference_stock_status()
    if reference.empty:
        return pd.DataFrame(
            [
                {
                    "Date": pd.NaT,
                    "Category": "Trang thai chinh thuc",
                    "Severity": SEVERITY_INFO,
                    "Message": (
                        "Chua cau hinh file data/reference/stock_status.csv nen he thong "
                        "chua co trang thai canh bao/kiem soat chinh thuc."
                    ),
                    "Value": np.nan,
                }
            ]
        )

    matched = reference[reference["ticker"] == valid_ticker].copy()
    if matched.empty:
        return pd.DataFrame(
            [
                {
                    "Date": pd.NaT,
                    "Category": "Trang thai chinh thuc",
                    "Severity": SEVERITY_INFO,
                    "Message": f"{valid_ticker}: Khong co canh bao chinh thuc trong file tham chieu.",
                    "Value": np.nan,
                }
            ]
        )

    rows: list[dict[str, object]] = []
    for record in matched.to_dict("records"):
        status = str(record.get("status", "")).strip()
        reason = str(record.get("reason", "")).strip()
        severity = str(record.get("severity", "")).strip().upper() or SEVERITY_MEDIUM
        if severity not in {SEVERITY_INFO, SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH}:
            severity = SEVERITY_MEDIUM
        status_text = status.lower()
        if not any(keyword in status_text for keyword in RISK_STATUS_KEYWORDS):
            severity = SEVERITY_INFO if severity == SEVERITY_MEDIUM else severity
        rows.append(
            {
                "Date": pd.to_datetime(record.get("updated_at"), errors="coerce"),
                "Category": "Trang thai chinh thuc",
                "Severity": severity,
                "Message": f"{valid_ticker}: {status}. {reason}".strip(),
                "Value": record.get("source", ""),
            }
        )
    return pd.DataFrame(rows)


def analyze_adjusted_price_effect(data: pd.DataFrame) -> pd.DataFrame:
    """Kiem tra chenh lech Close va Adj Close neu Yahoo Finance cung cap."""

    if ADJUSTED_CLOSE_COLUMN not in data.columns:
        return pd.DataFrame(
            [
                {
                    "Date": pd.NaT,
                    "Category": "Gia dieu chinh",
                    "Severity": SEVERITY_INFO,
                    "Message": "Yahoo Finance không cung cấp Adj Close trong tập dữ liệu hiện tại.",
                    "Value": np.nan,
                }
            ]
        )

    checked = data[[DATE_COLUMN, "Close", ADJUSTED_CLOSE_COLUMN]].dropna().copy()
    if checked.empty:
        return pd.DataFrame()

    checked["AdjustmentDiffPercent"] = (
        (checked["Close"] - checked[ADJUSTED_CLOSE_COLUMN]).abs()
        / checked["Close"].replace(0, np.nan)
        * 100
    )
    max_row = checked.loc[checked["AdjustmentDiffPercent"].idxmax()]
    latest_row = checked.iloc[-1]
    rows: list[dict[str, object]] = []

    if float(max_row["AdjustmentDiffPercent"]) > 1.0:
        rows.append(
            {
                "Date": max_row[DATE_COLUMN],
                "Category": "Gia dieu chinh",
                "Severity": SEVERITY_MEDIUM,
                "Message": (
                    "Close và Adj Close chênh lệch đáng kể; kết quả có thể bị ảnh hưởng "
                    "bởi cổ tức, chia tách hoặc thưởng cổ phiếu."
                ),
                "Value": float(max_row["AdjustmentDiffPercent"]),
            }
        )
    else:
        rows.append(
            {
                "Date": latest_row[DATE_COLUMN],
                "Category": "Gia dieu chinh",
                "Severity": SEVERITY_INFO,
                "Message": "Chưa phát hiện chênh lệch lớn giữa Close và Adj Close.",
                "Value": float(latest_row["AdjustmentDiffPercent"]),
            }
        )
    return pd.DataFrame(rows)


def detect_stock_status(ticker: str, data: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    """Kiem tra trang thai giao dich suy luan tu du lieu co san.

    Yahoo Finance khong cung cap trang thai chinh thuc nhu canh bao, kiem soat,
    han che giao dich, dinh chi hay huy niem yet. Ham nay chi dua ra canh bao
    suy luan dua tren tinh moi cua du lieu va volume.
    """

    valid_ticker = validate_ticker(ticker)
    rows: list[dict[str, object]] = [
        {
            "Date": pd.NaT,
            "Category": "Trang thai co phieu",
            "Severity": SEVERITY_INFO,
            "Message": (
                f"{valid_ticker}: Chưa có dữ liệu chính thức về diện cảnh báo/kiểm soát/"
                "hạn chế/đình chỉ/hủy niêm yết từ Yahoo Finance."
            ),
            "Value": np.nan,
        }
    ]

    if data.empty:
        rows.append(
            {
                "Date": pd.NaT,
                "Category": "Trang thai co phieu",
                "Severity": SEVERITY_HIGH,
                "Message": "Không có dữ liệu giao dịch để đánh giá trạng thái.",
                "Value": np.nan,
            }
        )
        return pd.DataFrame(rows)

    checked = data.sort_values(DATE_COLUMN).reset_index(drop=True)
    latest_date = pd.Timestamp(checked[DATE_COLUMN].iloc[-1]).date()
    current_date = today or date.today()
    stale_days = int(np.busday_count(latest_date, current_date)) if latest_date < current_date else 0
    if stale_days >= 10:
        rows.append(
            {
                "Date": pd.Timestamp(latest_date),
                "Category": "Trang thai co phieu",
                "Severity": SEVERITY_HIGH,
                "Message": "Dữ liệu giao dịch đã quá cũ; cần kiểm tra khả năng hạn chế/đình chỉ/hủy niêm yết.",
                "Value": stale_days,
            }
        )
    elif stale_days >= 5:
        rows.append(
            {
                "Date": pd.Timestamp(latest_date),
                "Category": "Trang thai co phieu",
                "Severity": SEVERITY_MEDIUM,
                "Message": "Dữ liệu mới nhất chậm hơn bình thường; cần kiểm tra trạng thái giao dịch.",
                "Value": stale_days,
            }
        )

    recent_zero_volume = checked.tail(5)["Volume"].fillna(0).eq(0).sum()
    if recent_zero_volume >= 3:
        rows.append(
            {
                "Date": checked[DATE_COLUMN].iloc[-1],
                "Category": "Trang thai co phieu",
                "Severity": SEVERITY_HIGH,
                "Message": "Nhiều phiên gần đây có volume bằng 0; cần kiểm tra hạn chế/đình chỉ giao dịch.",
                "Value": int(recent_zero_volume),
            }
        )

    return pd.DataFrame(rows)


def _consecutive_count(mask: pd.Series) -> int:
    """Dem so phien lien tiep o cuoi chuoi thoa dieu kien."""

    count = 0
    for value in reversed(mask.fillna(False).tolist()):
        if not value:
            break
        count += 1
    return count


def detect_market_anomalies(
    data: pd.DataFrame,
    ceiling_floor_threshold_percent: float = DEFAULT_CEILING_FLOOR_THRESHOLD_PERCENT,
    abnormal_price_change_percent: float = DEFAULT_ABNORMAL_PRICE_CHANGE_PERCENT,
    volume_spike_ratio: float = DEFAULT_VOLUME_SPIKE_RATIO,
    volume_drop_ratio: float = DEFAULT_VOLUME_DROP_RATIO,
) -> pd.DataFrame:
    """Phat hien tang tran/giam san lien tiep, bien dong gia va volume bat thuong."""

    if data.empty:
        return pd.DataFrame()

    checked = data.sort_values(DATE_COLUMN).reset_index(drop=True).copy()
    checked["DailyReturnPercent"] = checked["Close"].pct_change() * 100
    checked["VolumeMA20"] = checked["Volume"].rolling(window=20, min_periods=5).mean()
    checked["VolumeRatio"] = checked["Volume"] / checked["VolumeMA20"].replace(0, np.nan)
    latest = checked.iloc[-1]
    rows: list[dict[str, object]] = []

    ceiling_count = _consecutive_count(checked["DailyReturnPercent"] >= ceiling_floor_threshold_percent)
    floor_count = _consecutive_count(checked["DailyReturnPercent"] <= -ceiling_floor_threshold_percent)
    if ceiling_count >= 2:
        rows.append(
            {
                "Date": latest[DATE_COLUMN],
                "Category": "Tang tran lien tiep",
                "Severity": SEVERITY_MEDIUM,
                "Message": f"Có {ceiling_count} phiên tăng mạnh liên tiếp, rủi ro FOMO cao.",
                "Value": ceiling_count,
            }
        )
    if floor_count >= 2:
        rows.append(
            {
                "Date": latest[DATE_COLUMN],
                "Category": "Giam san lien tiep",
                "Severity": SEVERITY_HIGH,
                "Message": f"Có {floor_count} phiên giảm mạnh liên tiếp, rủi ro thanh khoản/giảm giá cao.",
                "Value": floor_count,
            }
        )

    latest_return = float(latest.get("DailyReturnPercent", np.nan))
    if np.isfinite(latest_return) and abs(latest_return) >= abnormal_price_change_percent:
        rows.append(
            {
                "Date": latest[DATE_COLUMN],
                "Category": "Bien dong gia bat thuong",
                "Severity": SEVERITY_MEDIUM,
                "Message": "Biến động giá phiên mới nhất vượt ngưỡng bất thường.",
                "Value": latest_return,
            }
        )

    latest_volume_ratio = float(latest.get("VolumeRatio", np.nan))
    if np.isfinite(latest_volume_ratio) and latest_volume_ratio >= volume_spike_ratio:
        rows.append(
            {
                "Date": latest[DATE_COLUMN],
                "Category": "Volume tang dot bien",
                "Severity": SEVERITY_MEDIUM,
                "Message": "Khối lượng giao dịch cao hơn trung bình 20 phiên.",
                "Value": latest_volume_ratio,
            }
        )
    elif np.isfinite(latest_volume_ratio) and latest_volume_ratio <= volume_drop_ratio:
        rows.append(
            {
                "Date": latest[DATE_COLUMN],
                "Category": "Volume giam dot bien",
                "Severity": SEVERITY_LOW,
                "Message": "Khối lượng giao dịch thấp hơn đáng kể so với trung bình 20 phiên.",
                "Value": latest_volume_ratio,
            }
        )

    return pd.DataFrame(rows)


def analyze_stock_risks(ticker: str, data: pd.DataFrame) -> tuple[pd.DataFrame, RiskSummary]:
    """Tong hop tat ca canh bao rui ro cua mot ma co phieu."""

    frames = [
        detect_reference_stock_status(ticker),
        analyze_adjusted_price_effect(data),
        detect_stock_status(ticker, data),
        detect_market_anomalies(data),
    ]
    alerts = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    if not alerts.empty:
        alerts["_SeverityScore"] = alerts["Severity"].map(_severity_score).fillna(0).astype(int)
        alerts = alerts.sort_values(["_SeverityScore", "Date"], ascending=[False, False], na_position="last")
        alerts = alerts.drop(columns=["_SeverityScore"])
    summary = summarize_risk_alerts(alerts)
    logger.info("Tong hop %s canh bao rui ro cho %s", len(alerts), ticker)
    return alerts, summary
