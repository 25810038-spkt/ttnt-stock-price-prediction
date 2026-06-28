"""Signal Generation Layer: sinh tin hieu BUY/SELL/HOLD tu ket qua du doan."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import DEFAULT_SIGNAL_THRESHOLD_PERCENT, DEFAULT_TREND_THRESHOLD_PERCENT


logger = logging.getLogger(__name__)

SIGNAL_BUY = "BUY"
SIGNAL_SELL = "SELL"
SIGNAL_HOLD = "HOLD"

TREND_UP = "UP"
TREND_DOWN = "DOWN"
TREND_SIDEWAYS = "SIDEWAYS"


@dataclass(frozen=True)
class TradingSignal:
    """Ket qua tin hieu giao dich cho mot moc du doan."""

    signal: str
    trend: str
    current_price: float
    predicted_price: float
    change_percent: float
    threshold_percent: float
    confidence: float
    recommendation: str
    reason: str
    risk_level: str = "INFO"
    risk_notes: str = ""


def calculate_change_percent(current_price: float, predicted_price: float) -> float:
    """Tinh phan tram bien dong giua gia hien tai va gia du doan."""

    if current_price <= 0:
        raise ValueError("current_price phai lon hon 0.")
    return float((predicted_price - current_price) / current_price * 100)


def predict_trend(
    current_price: float,
    predicted_price: float,
    neutral_threshold_percent: float = DEFAULT_TREND_THRESHOLD_PERCENT,
) -> str:
    """Du doan xu huong UP/DOWN/SIDEWAYS dua tren % bien dong."""

    change_percent = calculate_change_percent(current_price, predicted_price)
    if change_percent > neutral_threshold_percent:
        return TREND_UP
    if change_percent < -neutral_threshold_percent:
        return TREND_DOWN
    return TREND_SIDEWAYS


def generate_trading_signal(
    current_price: float,
    predicted_price: float,
    trend: str | None = None,
    threshold_percent: float = DEFAULT_SIGNAL_THRESHOLD_PERCENT,
    risk_level: str = "INFO",
    risk_notes: list[str] | None = None,
) -> TradingSignal:
    """Sinh tin hieu BUY/SELL/HOLD theo nguong bien dong, xu huong va rui ro."""

    if threshold_percent < 0:
        raise ValueError("threshold_percent khong duoc am.")

    change_percent = calculate_change_percent(current_price, predicted_price)
    trend_value = trend or predict_trend(current_price, predicted_price)
    confidence = float(min(abs(change_percent) / max(threshold_percent, 1e-9), 2.0) / 2.0)

    if change_percent >= threshold_percent and trend_value == TREND_UP:
        signal = SIGNAL_BUY
        recommendation = "Có thể cân nhắc mua"
        reason = "Giá dự đoán cao hơn giá hiện tại vượt ngưỡng và xu hướng tăng."
    elif change_percent <= -threshold_percent and trend_value == TREND_DOWN:
        signal = SIGNAL_SELL
        recommendation = "Có thể cân nhắc bán"
        reason = "Giá dự đoán thấp hơn giá hiện tại vượt ngưỡng và xu hướng giảm."
    else:
        signal = SIGNAL_HOLD
        recommendation = "Nên tiếp tục quan sát"
        reason = "Biến động dự đoán chưa đủ mạnh hoặc xu hướng chưa xác nhận."

    risk_note_text = " | ".join(risk_notes or [])
    if risk_level == "HIGH" and signal == SIGNAL_BUY:
        signal = SIGNAL_HOLD
        recommendation = "Nên quan sát thêm do rủi ro cao"
        reason = f"{reason} Rủi ro cao nên không ưu tiên tín hiệu BUY."
    elif risk_level in {"MEDIUM", "HIGH"} and risk_note_text:
        reason = f"{reason} Cần lưu ý cảnh báo rủi ro: {risk_note_text}"

    return TradingSignal(
        signal=signal,
        trend=trend_value,
        current_price=float(current_price),
        predicted_price=float(predicted_price),
        change_percent=float(change_percent),
        threshold_percent=float(threshold_percent),
        confidence=confidence,
        recommendation=recommendation,
        reason=reason,
        risk_level=risk_level,
        risk_notes=risk_note_text,
    )


def generate_signals_from_forecast(
    forecast: pd.DataFrame,
    current_price: float,
    threshold_percent: float = DEFAULT_SIGNAL_THRESHOLD_PERCENT,
    risk_level: str = "INFO",
    risk_notes: list[str] | None = None,
) -> pd.DataFrame:
    """Sinh bang tin hieu tu DataFrame du doan nhieu ngay."""

    if forecast.empty:
        raise ValueError("forecast rong, khong the sinh tin hieu.")
    if "Predicted" not in forecast.columns:
        raise ValueError("forecast can co cot Predicted.")

    rows: list[dict[str, object]] = []
    for record in forecast.to_dict("records"):
        signal = generate_trading_signal(
            current_price=current_price,
            predicted_price=float(record["Predicted"]),
            trend=str(record.get("Trend") or predict_trend(current_price, float(record["Predicted"]))),
            threshold_percent=threshold_percent,
            risk_level=risk_level,
            risk_notes=risk_notes,
        )
        signal_row = asdict(signal)
        signal_row.update(
            {
                "Step": record.get("Step"),
                "Date": record.get("Date"),
                "Predicted": float(record["Predicted"]),
            }
        )
        rows.append(signal_row)

    logger.info("Da sinh %s tin hieu giao dich", len(rows))
    return pd.DataFrame(rows)


def summarize_signal(signals: Iterable[TradingSignal]) -> TradingSignal:
    """Chon tin hieu dai dien tu nhieu moc du doan theo do manh bien dong."""

    signal_list = list(signals)
    if not signal_list:
        raise ValueError("Khong co tin hieu de tong hop.")
    return max(signal_list, key=lambda item: abs(item.change_percent))


def signal_strength_label(confidence: float) -> str:
    """Quy doi diem confidence thanh nhan de hien thi."""

    confidence_value = float(np.clip(confidence, 0.0, 1.0))
    if confidence_value >= 0.75:
        return "Mạnh"
    if confidence_value >= 0.4:
        return "Trung bình"
    return "Yếu"
