"""Streamlit UI cho he thong du doan gia co phieu."""

from __future__ import annotations

import importlib
import logging
from datetime import date
from time import perf_counter
from typing import Iterable

import joblib
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import src.config as config
import src.data_loader as data_loader
import src.evaluate as evaluate
import src.feature_engineering as feature_engineering
import src.predict as predict
import src.preprocessing as preprocessing
import src.prediction_history as prediction_history
import src.risk_analysis as risk_analysis
import src.signal_generator as signal_generator
import src.train_model as train_model_module


config = importlib.reload(config)
data_loader = importlib.reload(data_loader)
evaluate = importlib.reload(evaluate)
feature_engineering = importlib.reload(feature_engineering)
preprocessing = importlib.reload(preprocessing)
prediction_history = importlib.reload(prediction_history)
risk_analysis = importlib.reload(risk_analysis)
signal_generator = importlib.reload(signal_generator)
predict = importlib.reload(predict)
train_model_module = importlib.reload(train_model_module)

DEFAULT_BATCH_SIZE = config.DEFAULT_BATCH_SIZE
DEFAULT_FORECAST_HORIZON_DAYS = config.DEFAULT_FORECAST_HORIZON_DAYS
DEFAULT_LOOK_BACK_DAYS = config.DEFAULT_LOOK_BACK_DAYS
DEFAULT_LSTM_EPOCHS = config.DEFAULT_LSTM_EPOCHS
DEFAULT_SIGNAL_THRESHOLD_PERCENT = config.DEFAULT_SIGNAL_THRESHOLD_PERCENT
DEFAULT_START_DATE = config.DEFAULT_START_DATE
DEFAULT_TEST_SIZE = config.DEFAULT_TEST_SIZE
DEFAULT_VALIDATION_SIZE = config.DEFAULT_VALIDATION_SIZE
FEATURE_COLUMNS = config.FEATURE_COLUMNS
MODEL_DISPLAY_NAMES = config.MODEL_DISPLAY_NAMES
MODEL_LINEAR_REGRESSION = config.MODEL_LINEAR_REGRESSION
MODEL_LSTM = config.MODEL_LSTM
MODEL_RANDOM_FOREST = config.MODEL_RANDOM_FOREST
MODEL_TYPES = config.MODEL_TYPES
STOCK_GROUPS = config.STOCK_GROUPS
TICKER_LABELS = config.TICKER_LABELS
configure_logging = config.configure_logging
ensure_directories = config.ensure_directories
load_or_update_stock_data = data_loader.load_or_update_stock_data
save_processed_data = data_loader.save_processed_data
build_evaluation_table = evaluate.build_evaluation_table
build_split_evaluation_table = evaluate.build_split_evaluation_table
save_metrics_report = evaluate.save_metrics_report
select_best_model = evaluate.select_best_model
prepare_model_data = feature_engineering.prepare_model_data
forecast_future_closes = predict.forecast_future_closes
clean_stock_data = preprocessing.clean_stock_data
append_prediction_history = prediction_history.append_prediction_history
compare_predictions_with_actual = prediction_history.compare_predictions_with_actual
load_prediction_history = prediction_history.load_prediction_history
summarize_prediction_history_metrics = prediction_history.summarize_prediction_history_metrics
analyze_stock_risks = risk_analysis.analyze_stock_risks
generate_signals_from_forecast = signal_generator.generate_signals_from_forecast
signal_strength_label = signal_generator.signal_strength_label
TrainingResult = train_model_module.TrainingResult
train_model = train_model_module.train_model

configure_logging()
ensure_directories()
logger = logging.getLogger(__name__)

MODEL_OPTIONS = {
    MODEL_DISPLAY_NAMES[MODEL_LINEAR_REGRESSION]: MODEL_LINEAR_REGRESSION,
    MODEL_DISPLAY_NAMES[MODEL_RANDOM_FOREST]: MODEL_RANDOM_FOREST,
    MODEL_DISPLAY_NAMES[MODEL_LSTM]: MODEL_LSTM,
}
COMPARE_ALL_LABEL = "So sánh tất cả"
STATE_KEYS = ("training_results", "forecasts", "signals", "training_timings", "prediction_timings")
DISPLAY_COLUMN_LABELS = {
    "Model": "Mô hình",
    "ModelType": "Loại mô hình",
    "Dataset": "Tập dữ liệu",
    "Date": "Ngày",
    "Open": "Giá mở cửa",
    "High": "Giá cao nhất",
    "Low": "Giá thấp nhất",
    "Close": "Giá đóng cửa",
    "Adj Close": "Giá đóng cửa điều chỉnh",
    "PriceBasis": "Cơ sở giá",
    "Volume": "Khối lượng",
    "Target": "Giá mục tiêu",
    "TargetDate": "Ngày mục tiêu",
    "Actual": "Giá thực tế",
    "Predicted": "Giá dự đoán theo ngày",
    "Error": "Sai số",
    "Step": "Bước",
    "ChangePercent": "% biến động theo ngày",
    "StepChangePercent": "% biến động từng bước",
    "Trend": "Xu hướng theo ngày",
    "signal": "Tín hiệu",
    "trend": "Xu hướng",
    "current_price": "Giá hiện tại",
    "predicted_price": "Giá dự đoán tín hiệu",
    "change_percent": "% biến động tín hiệu",
    "threshold_percent": "Ngưỡng (%)",
    "confidence": "Độ tin cậy",
    "recommendation": "Gợi ý",
    "reason": "Lý do",
    "risk_level": "Mức rủi ro",
    "risk_notes": "Cảnh báo rủi ro",
    "Category": "Loại cảnh báo",
    "Severity": "Mức độ",
    "Message": "Nội dung",
    "Value": "Giá trị",
    "ticker": "Mã cổ phiếu",
    "prediction_date": "Ngày dự đoán",
    "current_price": "Giá hiện tại",
    "predicted_price": "Giá dự đoán",
    "target_date": "Ngày mục tiêu",
    "model_type": "Loại mô hình",
    "model_name": "Mô hình",
    "actual_price": "Giá thực tế",
    "error": "Sai số",
    "absolute_error": "Sai số tuyệt đối",
    "error_percent": "% sai số",
    "Sample Count": "Số mẫu",
    "MAE": "MAE (VND)",
    "MSE": "MSE (VND²)",
    "RMSE": "RMSE (VND)",
    "R2 Score": "Điểm R²",
    "MAPE": "MAPE (%)",
    "MA_5": "MA 5",
    "MA_10": "MA 10",
    "MA_20": "MA 20",
    "MA_30": "MA 30",
    "MA_50": "MA 50",
    "EMA_12": "EMA 12",
    "EMA_26": "EMA 26",
    "RSI_14": "RSI 14",
    "MACD_Signal": "Đường tín hiệu MACD",
    "MACD_Hist": "Histogram MACD",
    "Daily_Return": "Tỷ suất sinh lời ngày",
    "Volatility_10": "Độ biến động 10 phiên",
    "High_Low_Spread": "Biên độ cao-thấp",
    "Open_Close_Return": "Tỷ suất mở-đóng cửa",
    "Volume_Change": "% thay đổi khối lượng",
    "Train RMSE": "RMSE tập huấn luyện",
    "Validation RMSE": "RMSE tập xác thực",
    "Test RMSE": "RMSE tập kiểm thử",
    "Train MAE": "MAE tập huấn luyện",
    "Validation MAE": "MAE tập xác thực",
    "Test MAE": "MAE tập kiểm thử",
    "Train R²": "R² tập huấn luyện",
    "Validation R²": "R² tập xác thực",
    "Test R²": "R² tập kiểm thử",
    "Training Time": "Thời gian huấn luyện (giây)",
    "Prediction Time": "Thời gian dự đoán (giây)",
}
VND_VALUE_COLUMNS = {
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Target",
    "Actual",
    "Predicted",
    "Error",
    "current_price",
    "predicted_price",
    "actual_price",
    "error",
    "absolute_error",
    "Giá ngày tới",
    "Giá mốc cuối",
}
METRIC_INTEGER_COLUMNS = {"MAE", "MSE", "RMSE"}
METRIC_DECIMAL_COLUMNS = {"R2 Score", "MAPE"}
PRICE_OVERLAY_COLUMNS = ("Open", "High", "Low")
PRICE_INDICATOR_COLUMNS = ("MA_5", "MA_10", "MA_20", "MA_30", "MA_50", "EMA_12", "EMA_26")
VOLUME_INDICATOR_COLUMNS = ("Volume_Change",)
MOMENTUM_INDICATOR_COLUMNS = ("RSI_14",)
MACD_INDICATOR_COLUMNS = ("MACD", "MACD_Signal", "MACD_Hist")
RETURN_INDICATOR_COLUMNS = ("Daily_Return", "Volatility_10")
SPREAD_INDICATOR_COLUMNS = ("High_Low_Spread", "Open_Close_Return")
TECHNICAL_INDICATOR_COLUMNS = (
    *PRICE_INDICATOR_COLUMNS,
    *MOMENTUM_INDICATOR_COLUMNS,
    *MACD_INDICATOR_COLUMNS,
    *RETURN_INDICATOR_COLUMNS,
    *SPREAD_INDICATOR_COLUMNS,
    *VOLUME_INDICATOR_COLUMNS,
)
RISK_LEVEL_LABELS = {
    "INFO": "Bình thường",
    "LOW": "Thấp",
    "MEDIUM": "Trung bình",
    "HIGH": "Cao",
}
DATASET_LABELS = {
    "train": "Huấn luyện",
    "validation": "Xác thực",
    "test": "Kiểm thử",
}
RISK_CATEGORY_LABELS = {
    "Gia dieu chinh": "Giá điều chỉnh",
    "Trang thai co phieu": "Trạng thái cổ phiếu",
    "Tang tran lien tiep": "Tăng trần liên tiếp",
    "Giam san lien tiep": "Giảm sàn liên tiếp",
    "Bien dong gia bat thuong": "Biến động giá bất thường",
    "Volume tang dot bien": "Khối lượng tăng đột biến",
    "Volume giam dot bien": "Khối lượng giảm đột biến",
}


def load_pipeline_data(
    ticker: str,
    start_date: date,
    end_date: date,
    force_refresh: bool = False,
    use_adjusted_prices: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tai data, lam sach va tao feature cho train/predict."""

    raw_data = load_or_update_stock_data(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        force_refresh=force_refresh,
    )
    cleaned_data = clean_stock_data(raw_data)
    training_data = prepare_model_data(
        cleaned_data,
        drop_missing_target=True,
        use_adjusted_prices=use_adjusted_prices,
    )
    prediction_data = prepare_model_data(
        cleaned_data,
        drop_missing_target=False,
        use_adjusted_prices=use_adjusted_prices,
    )
    save_processed_data(ticker, training_data)
    return cleaned_data, training_data, prediction_data


def clear_context_state(context_signature: tuple[str, ...]) -> None:
    """Xoa ket qua cu khi nguoi dung doi ticker hoac khoang ngay."""

    if st.session_state.get("context_signature") != context_signature:
        st.session_state["context_signature"] = context_signature
        for key in STATE_KEYS:
            st.session_state.pop(key, None)


def get_selected_model_types(selected_model_label: str) -> tuple[str, ...]:
    """Lay danh sach model can train/predict tu lua chon UI."""

    if selected_model_label == COMPARE_ALL_LABEL:
        return MODEL_TYPES
    return (MODEL_OPTIONS[selected_model_label],)


def round_numeric(data: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    """Lam tron cac cot numeric de hien thi gon hon."""

    rounded = data.copy()
    numeric_columns = rounded.select_dtypes(include="number").columns
    rounded[numeric_columns] = rounded[numeric_columns].round(digits)
    return rounded


def format_vnd(value: object, suffix: str = "VND") -> str:
    """Dinh dang gia tri so thanh tien Viet Nam dong de hien thi tren UI."""

    if pd.isna(value):
        return ""
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return str(value)
    formatted = f"{amount:,.0f}".replace(",", ".")
    return f"{formatted} {suffix}"


def format_integer_metric(value: object) -> str:
    """Dinh dang metric dang so nguyen, tach hang nghin bang dau cham."""

    if pd.isna(value):
        return ""
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{amount:,.0f}".replace(",", ".")


def format_decimal_metric(value: object, digits: int = 4) -> str:
    """Dinh dang metric khong co don vi nhu R2 Score va MAPE."""

    if pd.isna(value):
        return ""
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{amount:.{digits}f}"


def format_risk_level(value: object) -> str:
    """Doi muc rui ro tieng Anh sang nhan tieng Viet khi hien thi."""

    if pd.isna(value):
        return ""
    return RISK_LEVEL_LABELS.get(str(value), str(value))


def format_dataset_name(value: object) -> str:
    """Doi ten tap du lieu sang tieng Viet khi hien thi."""

    if pd.isna(value):
        return ""
    return DATASET_LABELS.get(str(value), str(value))


def format_risk_category(value: object) -> str:
    """Doi loai canh bao rui ro sang tieng Viet co dau khi hien thi."""

    if pd.isna(value):
        return ""
    return RISK_CATEGORY_LABELS.get(str(value), str(value))


def localize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Doi ten cac cot ky thuat sang tieng Viet khi hien thi tren UI."""

    display_data = data.copy()
    for column in display_data.columns:
        column_name = str(column)
        if column_name in VND_VALUE_COLUMNS:
            display_data[column] = display_data[column].apply(format_vnd)
        elif column_name in METRIC_INTEGER_COLUMNS:
            display_data[column] = display_data[column].apply(format_integer_metric)
        elif column_name in METRIC_DECIMAL_COLUMNS:
            display_data[column] = display_data[column].apply(format_decimal_metric)
        elif column_name in {"risk_level", "Severity"}:
            display_data[column] = display_data[column].apply(format_risk_level)
        elif column_name == "Dataset":
            display_data[column] = display_data[column].apply(format_dataset_name)
        elif column_name == "Category":
            display_data[column] = display_data[column].apply(format_risk_category)
    localized = display_data.rename(columns=DISPLAY_COLUMN_LABELS).copy()
    seen: dict[str, int] = {}
    unique_columns: list[str] = []
    for column in localized.columns:
        column_name = str(column)
        count = seen.get(column_name, 0)
        if count:
            unique_columns.append(f"{column_name} ({count + 1})")
        else:
            unique_columns.append(column_name)
        seen[column_name] = count + 1
    localized.columns = unique_columns
    return localized


def make_price_chart(data: pd.DataFrame, ticker: str) -> go.Figure:
    """Tao bieu do gia thuc te bang Plotly."""

    figure = go.Figure()
    figure.add_trace(
        go.Candlestick(
            x=data["Date"],
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="Giá OHLC",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Close"],
            mode="lines",
            name="Giá đóng cửa",
            line={"width": 1.8, "color": "#2563eb"},
            hovertemplate="%{x}<br>Giá đóng cửa: %{y:,.0f} VND<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Giá thực tế - {ticker}",
        xaxis_title="Ngày",
        yaxis_title="Giá đóng cửa",
        height=480,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        xaxis_rangeslider_visible=False,
        yaxis={"tickformat": ",.0f", "ticksuffix": " VND"},
    )
    return figure


def make_prediction_chart(predictions: pd.DataFrame, title: str) -> go.Figure:
    """Tao bieu do Actual vs Predicted bang Plotly."""

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=predictions["Date"],
            y=predictions["Actual"],
            mode="lines",
            name="Giá thực tế",
            line={"width": 2, "color": "#111827"},
            hovertemplate="%{x}<br>Giá thực tế: %{y:,.0f} VND<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=predictions["Date"],
            y=predictions["Predicted"],
            mode="lines",
            name="Giá dự đoán",
            line={"width": 2, "color": "#dc2626"},
            hovertemplate="%{x}<br>Giá dự đoán: %{y:,.0f} VND<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="Ngày",
        yaxis_title="Giá đóng cửa",
        height=440,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        hovermode="x unified",
        yaxis={"tickformat": ",.0f", "ticksuffix": " VND"},
    )
    return figure


def make_forecast_chart(
    forecasts: dict[str, pd.DataFrame],
    current_price: float,
) -> go.Figure:
    """Tao bieu do du doan nhieu ngay cho mot hoac nhieu model."""

    figure = go.Figure()
    for model_type, forecast in forecasts.items():
        if forecast.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=forecast["Date"],
                y=forecast["Predicted"],
                mode="lines+markers",
                name=MODEL_DISPLAY_NAMES.get(model_type, model_type),
                hovertemplate="%{x}<br>Giá dự đoán: %{y:,.0f} VND<extra></extra>",
            )
        )
    figure.add_hline(
        y=current_price,
        line_dash="dash",
        line_color="#6b7280",
        annotation_text="Giá hiện tại",
    )
    figure.update_layout(
        title="Dự đoán giá đóng cửa các ngày tới",
        xaxis_title="Ngày",
        yaxis_title="Giá đóng cửa dự đoán",
        height=420,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        hovermode="x unified",
        yaxis={"tickformat": ",.0f", "ticksuffix": " VND"},
    )
    return figure


def make_metric_chart(metrics_by_model: dict[str, dict[str, float]]) -> go.Figure:
    """Tao bieu do so sanh MAE, MSE, RMSE, R2, MAPE."""

    metric_columns = ["MAE", "MSE", "RMSE", "R2 Score", "MAPE"]
    model_names = [MODEL_DISPLAY_NAMES.get(model_type, model_type) for model_type in metrics_by_model]
    figure = go.Figure()
    for metric in metric_columns:
        values = [metrics.get(metric) for metrics in metrics_by_model.values()]
        figure.add_trace(go.Bar(name=metric, x=model_names, y=values))
    figure.update_layout(
        title="So sánh chỉ số đánh giá",
        xaxis_title="Mô hình",
        yaxis_title="Giá trị chỉ số",
        barmode="group",
        height=420,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return figure


def make_trend_chart(forecast: pd.DataFrame, model_name: str) -> go.Figure:
    """Tao bieu do % bien dong theo tung ngay du doan."""

    figure = go.Figure()
    colors = forecast["ChangePercent"].apply(lambda value: "#16a34a" if value >= 0 else "#dc2626")
    figure.add_trace(
        go.Bar(
            x=forecast["Date"],
            y=forecast["ChangePercent"],
            marker_color=colors,
            name="% biến động",
        )
    )
    figure.update_layout(
        title=f"Xu hướng dự đoán - {model_name}",
        xaxis_title="Ngày",
        yaxis_title="% biến động so với giá hiện tại",
        height=360,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return figure


def get_primary_model_type(
    selected_model_types: Iterable[str],
    forecasts: dict[str, pd.DataFrame],
    training_results: dict[str, TrainingResult],
) -> str | None:
    """Chon model uu tien de hien thi tren dashboard."""

    for model_type in selected_model_types:
        if model_type in forecasts or model_type in training_results:
            return model_type
    if forecasts:
        return next(iter(forecasts))
    if training_results:
        return next(iter(training_results))
    return next(iter(selected_model_types), None)


def get_forecast_row(forecasts: dict[str, pd.DataFrame], model_type: str | None) -> pd.Series | None:
    """Lay dong du doan ngay ke tiep cua model dang duoc chon."""

    if not model_type or model_type not in forecasts or forecasts[model_type].empty:
        return None
    return forecasts[model_type].iloc[0]


def get_signal_row(signals: dict[str, pd.DataFrame], model_type: str | None) -> pd.Series | None:
    """Lay dong tin hieu tuong ung voi ngay du doan gan nhat."""

    if not model_type or model_type not in signals or signals[model_type].empty:
        return None
    return signals[model_type].iloc[0]


def render_dashboard_metrics(
    ticker: str,
    current_price: float,
    forecasts: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    metrics_by_model: dict[str, dict[str, float]],
    active_model_type: str | None,
) -> None:
    """Hien thi cac metric card tong quan cho dashboard."""

    forecast_row = get_forecast_row(forecasts, active_model_type)
    signal_row = get_signal_row(signals, active_model_type)
    predicted_price = float(forecast_row["Predicted"]) if forecast_row is not None else None
    difference = predicted_price - current_price if predicted_price is not None else None
    change_percent = difference / current_price * 100 if difference is not None and current_price else None
    trend = str(forecast_row["Trend"]) if forecast_row is not None and "Trend" in forecast_row else "-"
    signal = str(signal_row["signal"]) if signal_row is not None and "signal" in signal_row else "-"
    model_name = MODEL_DISPLAY_NAMES.get(active_model_type or "", active_model_type or "-")
    model_metrics = metrics_by_model.get(active_model_type or "", {})
    r2_score = model_metrics.get("R2 Score")
    rmse = model_metrics.get("RMSE")
    accuracy_value = f"R² {r2_score:.4f}" if r2_score is not None else "-"
    accuracy_delta = f"RMSE {format_integer_metric(rmse)}" if rmse is not None else None

    first_row = st.columns(5)
    first_row[0].metric("Mã cổ phiếu", ticker.replace(".VN", ""))
    first_row[1].metric("Giá hiện tại", format_vnd(current_price))
    first_row[2].metric(
        "Giá dự đoán",
        format_vnd(predicted_price) if predicted_price is not None else "-",
    )
    first_row[3].metric(
        "Chênh lệch",
        format_vnd(difference) if difference is not None else "-",
        f"{change_percent:.2f}%" if change_percent is not None else None,
    )
    first_row[4].metric("% thay đổi", f"{change_percent:.2f}%" if change_percent is not None else "-")

    second_row = st.columns(4)
    second_row[0].metric("Xu hướng", trend)
    second_row[1].metric("Tín hiệu", signal)
    second_row[2].metric("Mô hình", model_name)
    second_row[3].metric("Độ chính xác", accuracy_value, accuracy_delta)


def make_dashboard_price_chart(
    data: pd.DataFrame,
    forecasts: dict[str, pd.DataFrame],
    visible_price_columns: Iterable[str],
) -> go.Figure:
    """Tao bieu do gia chinh gom Close, Open/High/Low tuy chon va du doan."""

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Close"],
            mode="lines",
            name="Giá đóng cửa",
            line={"width": 2.2, "color": "#2563eb"},
            hovertemplate="%{x}<br>Giá đóng cửa: %{y:,.0f} VND<extra></extra>",
        )
    )
    overlay_styles = {
        "Open": {"color": "#64748b", "dash": "dot"},
        "High": {"color": "#16a34a", "dash": "dash"},
        "Low": {"color": "#dc2626", "dash": "dash"},
    }
    for column in visible_price_columns:
        if column not in data.columns:
            continue
        style = overlay_styles.get(column, {"color": "#6b7280", "dash": "dot"})
        figure.add_trace(
            go.Scatter(
                x=data["Date"],
                y=data[column],
                mode="lines",
                name=DISPLAY_COLUMN_LABELS.get(column, column),
                line={"width": 1.3, **style},
                hovertemplate=(
                    f"%{{x}}<br>{DISPLAY_COLUMN_LABELS.get(column, column)}: "
                    "%{y:,.0f} VND<extra></extra>"
                ),
            )
        )

    for model_type, forecast in forecasts.items():
        if forecast.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=forecast["Date"],
                y=forecast["Predicted"],
                mode="lines+markers",
                name=f"Giá dự đoán - {MODEL_DISPLAY_NAMES.get(model_type, model_type)}",
                line={"width": 2.2},
                hovertemplate="%{x}<br>Giá dự đoán: %{y:,.0f} VND<extra></extra>",
            )
        )

    figure.update_layout(
        title="Biểu đồ giá",
        xaxis_title="Ngày",
        yaxis_title="Giá (VND)",
        height=520,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        hovermode="x unified",
        dragmode="pan",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        xaxis={"rangeslider": {"visible": False}},
        yaxis={"tickformat": ",.0f", "ticksuffix": " VND"},
    )
    return figure


def make_technical_indicator_chart(
    data: pd.DataFrame,
    selected_indicators: Iterable[str],
) -> go.Figure:
    """Tao bieu do ky thuat nhieu panel co chung truc thoi gian."""

    selected = set(selected_indicators)
    figure = make_subplots(
        rows=6,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=[0.3, 0.13, 0.12, 0.16, 0.14, 0.15],
        specs=[[{}], [{"secondary_y": True}], [{}], [{}], [{}], [{}]],
        subplot_titles=(
            "Giá và đường trung bình",
            "Khối lượng",
            "Động lượng",
            "MACD",
            "Tỷ suất sinh lời",
            "Biên độ dao động",
        ),
    )

    figure.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Close"],
            mode="lines",
            name="Giá đóng cửa",
            line={"width": 2, "color": "#2563eb"},
            hovertemplate="%{x}<br>Giá đóng cửa: %{y:,.0f} VND<extra></extra>",
        ),
        row=1,
        col=1,
    )
    for column in PRICE_INDICATOR_COLUMNS:
        if column in selected and column in data.columns:
            figure.add_trace(
                go.Scatter(
                    x=data["Date"],
                    y=data[column],
                    mode="lines",
                    name=DISPLAY_COLUMN_LABELS.get(column, column),
                    line={"width": 1.4},
                ),
                row=1,
                col=1,
            )

    if "Volume" in data.columns:
        figure.add_trace(
            go.Bar(
                x=data["Date"],
                y=data["Volume"],
                name="Khối lượng",
                marker_color="#94a3b8",
                opacity=0.55,
                hovertemplate="%{x}<br>Khối lượng: %{y:,.0f}<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
    if "Volume_Change" in selected and "Volume_Change" in data.columns:
        figure.add_trace(
            go.Scatter(
                x=data["Date"],
                y=data["Volume_Change"],
                mode="lines",
                name="% thay đổi khối lượng",
                line={"width": 1.5, "color": "#f97316"},
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    if "RSI_14" in selected and "RSI_14" in data.columns:
        figure.add_trace(
            go.Scatter(x=data["Date"], y=data["RSI_14"], mode="lines", name="RSI_14", line={"color": "#7c3aed"}),
            row=3,
            col=1,
        )
        figure.add_hline(y=70, line_dash="dot", line_color="#dc2626", row=3, col=1)
        figure.add_hline(y=30, line_dash="dot", line_color="#16a34a", row=3, col=1)

    for column in ("MACD", "MACD_Signal"):
        if column in selected and column in data.columns:
            figure.add_trace(
                go.Scatter(
                    x=data["Date"],
                    y=data[column],
                    mode="lines",
                    name=DISPLAY_COLUMN_LABELS.get(column, column),
                    line={"width": 1.6},
                ),
                row=4,
                col=1,
            )
    if "MACD_Hist" in selected and "MACD_Hist" in data.columns:
        colors = data["MACD_Hist"].apply(lambda value: "#16a34a" if value >= 0 else "#dc2626")
        figure.add_trace(
            go.Bar(
                x=data["Date"],
                y=data["MACD_Hist"],
                name=DISPLAY_COLUMN_LABELS.get("MACD_Hist", "MACD_Hist"),
                marker_color=colors,
                opacity=0.55,
            ),
            row=4,
            col=1,
        )

    for column in RETURN_INDICATOR_COLUMNS:
        if column in selected and column in data.columns:
            figure.add_trace(
                go.Scatter(
                    x=data["Date"],
                    y=data[column],
                    mode="lines",
                    name=DISPLAY_COLUMN_LABELS.get(column, column),
                    line={"width": 1.5},
                ),
                row=5,
                col=1,
            )

    for column in SPREAD_INDICATOR_COLUMNS:
        if column in selected and column in data.columns:
            figure.add_trace(
                go.Scatter(
                    x=data["Date"],
                    y=data[column],
                    mode="lines",
                    name=DISPLAY_COLUMN_LABELS.get(column, column),
                    line={"width": 1.5},
                ),
                row=6,
                col=1,
            )

    figure.update_layout(
        title="Chỉ báo kỹ thuật",
        height=980,
        margin={"l": 20, "r": 20, "t": 80, "b": 20},
        hovermode="x unified",
        dragmode="pan",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    figure.update_yaxes(title_text="Giá (VND)", row=1, col=1, tickformat=",.0f")
    figure.update_yaxes(title_text="Khối lượng", row=2, col=1, secondary_y=False, tickformat=",.0f")
    figure.update_yaxes(title_text="% thay đổi khối lượng", row=2, col=1, secondary_y=True)
    figure.update_yaxes(title_text="RSI", row=3, col=1)
    figure.update_yaxes(title_text="MACD", row=4, col=1)
    figure.update_yaxes(title_text="Tỷ suất", row=5, col=1)
    figure.update_yaxes(title_text="Biên độ", row=6, col=1)
    return figure


def build_feature_table(data: pd.DataFrame) -> pd.DataFrame:
    """Lay bang feature hien thi tu config, khong hard-code ngoai FEATURE_COLUMNS."""

    display_columns = ["Date", *FEATURE_COLUMNS, "Target", "TargetDate"]
    existing_columns = [column for column in display_columns if column in data.columns]
    return data[existing_columns].copy()


def filter_table_by_search(data: pd.DataFrame, query: str) -> pd.DataFrame:
    """Loc bang feature theo chuoi search don gian."""

    if not query.strip():
        return data
    normalized_query = query.strip().lower()
    mask = data.astype(str).apply(
        lambda column: column.str.lower().str.contains(normalized_query, na=False),
        axis=0,
    ).any(axis=1)
    return data.loc[mask]


def make_feature_correlation_heatmap(data: pd.DataFrame) -> go.Figure:
    """Tao heatmap tuong quan giua cac feature numeric."""

    columns = [column for column in FEATURE_COLUMNS if column in data.columns]
    numeric_data = data[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if numeric_data.empty:
        figure = go.Figure()
        figure.add_annotation(text="Không đủ dữ liệu để tính tương quan.", showarrow=False)
        figure.update_layout(height=420, margin={"l": 20, "r": 20, "t": 60, "b": 20})
        return figure

    correlation = numeric_data.corr()
    labels = [DISPLAY_COLUMN_LABELS.get(column, column) for column in correlation.columns]
    figure = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            hovertemplate="%{y} ↔ %{x}<br>Tương quan: %{z:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Ma trận tương quan giữa các đặc trưng",
        height=720,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return figure


def make_feature_importance_chart(training_results: dict[str, TrainingResult]) -> go.Figure:
    """Hien thi feature importance neu da train Random Forest."""

    result = training_results.get(MODEL_RANDOM_FOREST)
    figure = go.Figure()
    if result is None:
        figure.add_annotation(text="Chưa có Random Forest Regressor để hiển thị độ quan trọng đặc trưng.", showarrow=False)
        figure.update_layout(height=420)
        return figure

    try:
        artifact = joblib.load(result.model_path)
        model = artifact.get("model")
        importances = getattr(model, "feature_importances_", None)
        feature_columns = list(artifact.get("feature_columns", FEATURE_COLUMNS))
    except Exception as exc:
        logger.exception("Khong the load feature importance")
        figure.add_annotation(text=f"Không thể đọc độ quan trọng đặc trưng: {exc}", showarrow=False)
        figure.update_layout(height=420)
        return figure

    if importances is None:
        figure.add_annotation(text="Mô hình hiện tại không có thuộc tính feature_importances_.", showarrow=False)
        figure.update_layout(height=420)
        return figure

    importance_table = (
        pd.DataFrame({"Feature": feature_columns, "Importance": importances})
        .sort_values("Importance", ascending=True)
        .tail(20)
    )
    figure.add_trace(
        go.Bar(
            x=importance_table["Importance"],
            y=importance_table["Feature"],
            orientation="h",
            marker_color="#2563eb",
            hovertemplate="%{y}<br>Độ quan trọng: %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Độ quan trọng đặc trưng - Random Forest Regressor",
        xaxis_title="Độ quan trọng",
        yaxis_title="Đặc trưng",
        height=560,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return figure


def build_model_comparison_table(
    training_results: dict[str, TrainingResult],
    training_timings: dict[str, float],
    prediction_timings: dict[str, float],
) -> pd.DataFrame:
    """Tao bang so sanh model voi metric Train/Validation/Test va thoi gian chay."""

    rows: list[dict[str, object]] = []
    for model_type, result in training_results.items():
        split_metrics = getattr(result, "metrics_by_split", {"test": result.metrics})
        train_metrics = split_metrics.get("train", {})
        validation_metrics = split_metrics.get("validation", {})
        test_metrics = split_metrics.get("test", result.metrics)
        rows.append(
            {
                "Model": MODEL_DISPLAY_NAMES.get(model_type, model_type),
                "Train RMSE": train_metrics.get("RMSE"),
                "Validation RMSE": validation_metrics.get("RMSE"),
                "Test RMSE": test_metrics.get("RMSE"),
                "Train MAE": train_metrics.get("MAE"),
                "Validation MAE": validation_metrics.get("MAE"),
                "Test MAE": test_metrics.get("MAE"),
                "Train R²": train_metrics.get("R2 Score"),
                "Validation R²": validation_metrics.get("R2 Score"),
                "Test R²": test_metrics.get("R2 Score"),
                "MAPE": test_metrics.get("MAPE"),
                "Training Time": training_timings.get(model_type),
                "Prediction Time": prediction_timings.get(model_type),
            }
        )
    return pd.DataFrame(rows)


def make_performance_chart(metrics_by_model: dict[str, dict[str, float]]) -> go.Figure:
    """Tao dashboard chart so sanh RMSE, MAE, MAPE va R2 theo model."""

    metric_layout = [("RMSE", 1, 1), ("MAE", 1, 2), ("MAPE", 2, 1), ("R2 Score", 2, 2)]
    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("RMSE", "MAE", "MAPE", "Điểm R²"),
        horizontal_spacing=0.1,
        vertical_spacing=0.16,
    )
    model_names = [MODEL_DISPLAY_NAMES.get(model_type, model_type) for model_type in metrics_by_model]
    for metric, row, col in metric_layout:
        values = [metrics.get(metric) for metrics in metrics_by_model.values()]
        figure.add_trace(
            go.Bar(x=model_names, y=values, name=metric, hovertemplate="%{x}<br>%{y:.4f}<extra></extra>"),
            row=row,
            col=col,
        )
    figure.update_layout(
        title="Biểu đồ so sánh hiệu năng mô hình",
        height=620,
        showlegend=False,
        margin={"l": 20, "r": 20, "t": 80, "b": 20},
    )
    return figure


def build_prediction_result_table(
    training_results: dict[str, TrainingResult],
    active_model_type: str | None,
) -> pd.DataFrame:
    """Tong hop ket qua Actual vs Prediction moi nhat tren tap test."""

    if not active_model_type or active_model_type not in training_results:
        return pd.DataFrame()
    result = training_results[active_model_type]
    if result.predictions.empty:
        return pd.DataFrame()
    latest_prediction = result.predictions.tail(1).iloc[0]
    metrics = result.metrics
    return pd.DataFrame(
        [
            {
                "Model": result.display_name,
                "Date": latest_prediction["Date"],
                "Actual": latest_prediction["Actual"],
                "Predicted": latest_prediction["Predicted"],
                "Error": latest_prediction["Error"],
                "MAE": metrics.get("MAE"),
                "RMSE": metrics.get("RMSE"),
                "MAPE": metrics.get("MAPE"),
                "R2 Score": metrics.get("R2 Score"),
            }
        ]
    )


def render_training_result(result: TrainingResult) -> None:
    """Hien thi metric, bieu do va mau du doan cua mot model."""

    st.subheader(result.display_name)
    st.caption(f"Mô hình đã lưu: `{result.model_path}`")
    prediction_chart_path = getattr(result, "prediction_chart_path", None)
    if prediction_chart_path:
        st.caption(f"Biểu đồ báo cáo đã lưu: `{prediction_chart_path}`")
    split_sizes = getattr(result, "split_sizes", {})
    if split_sizes:
        st.caption(
            "Kích thước tập dữ liệu: "
            f"Huấn luyện={split_sizes.get('train', 0)}, "
            f"Xác thực={split_sizes.get('validation', 0)}, "
            f"Kiểm thử={split_sizes.get('test', 0)}"
        )
    split_metrics_table = build_split_evaluation_table(
        {result.model_type: getattr(result, "metrics_by_split", {"test": result.metrics})}
    )
    st.dataframe(localize_columns(round_numeric(split_metrics_table)), use_container_width=True, hide_index=True)
    st.plotly_chart(
        make_prediction_chart(
            result.predictions,
            f"Giá thực tế và giá dự đoán - {result.display_name}",
        ),
        use_container_width=True,
        key=f"prediction_backtest_chart_{result.model_type}",
    )
    st.dataframe(
        localize_columns(round_numeric(result.predictions.tail(20))),
        use_container_width=True,
        hide_index=True,
    )


def build_forecasts_and_signals(
    ticker: str,
    model_types: Iterable[str],
    prediction_data: pd.DataFrame,
    current_price: float,
    horizon_days: int,
    signal_threshold_percent: float,
    risk_summary: risk_analysis.RiskSummary | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], list[str], dict[str, float]]:
    """Du doan nhieu ngay va sinh tin hieu cho tung model."""

    forecasts: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    prediction_timings: dict[str, float] = {}

    for model_type in model_types:
        try:
            started_at = perf_counter()
            forecast = forecast_future_closes(
                ticker=ticker,
                model_type=model_type,
                featured_data=prediction_data,
                horizon_days=horizon_days,
            )
            signal_table = generate_signals_from_forecast(
                forecast,
                current_price=current_price,
                threshold_percent=signal_threshold_percent,
                risk_level=risk_summary.level if risk_summary else "INFO",
                risk_notes=risk_summary.notes if risk_summary else None,
            )
            forecasts[model_type] = forecast
            signals[model_type] = signal_table
            prediction_timings[model_type] = perf_counter() - started_at
        except FileNotFoundError as exc:
            errors.append(f"{MODEL_DISPLAY_NAMES[model_type]} chưa có mô hình đã huấn luyện: {exc}")
        except Exception as exc:
            logger.exception("Loi du doan model %s", model_type)
            errors.append(f"{MODEL_DISPLAY_NAMES[model_type]} lỗi dự đoán: {exc}")

    return forecasts, signals, errors, prediction_timings


def save_prediction_histories(
    ticker: str,
    current_price: float,
    forecasts: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    risk_summary: risk_analysis.RiskSummary,
) -> None:
    """Luu lich su du doan cho tung model sau khi train/predict thanh cong."""

    for model_type, forecast in forecasts.items():
        append_prediction_history(
            ticker=ticker,
            model_type=model_type,
            current_price=current_price,
            forecast=forecast,
            signals=signals.get(model_type, pd.DataFrame()),
            risk_level=risk_summary.level,
            risk_notes=risk_summary.notes,
        )


def build_prediction_summary(
    forecasts: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Tao bang tong hop 4 chuc nang du doan chinh va tin hieu."""

    rows: list[dict[str, object]] = []
    for model_type, forecast in forecasts.items():
        if forecast.empty:
            continue
        first_row = forecast.iloc[0]
        last_row = forecast.iloc[-1]
        signal_row = signals.get(model_type, pd.DataFrame()).tail(1)
        signal_value = signal_row["signal"].iloc[0] if not signal_row.empty else ""
        confidence = float(signal_row["confidence"].iloc[0]) if not signal_row.empty else 0.0
        rows.append(
            {
                "Model": MODEL_DISPLAY_NAMES.get(model_type, model_type),
                "Ngày tới": pd.Timestamp(first_row["Date"]).date().isoformat(),
                "Giá ngày tới": float(first_row["Predicted"]),
                "Giá mốc cuối": float(last_row["Predicted"]),
                "Số ngày": int(last_row["Step"]),
                "Xu hướng": str(last_row["Trend"]),
                "% biến động": float(last_row["ChangePercent"]),
                "Tín hiệu": signal_value,
                "Độ mạnh": signal_strength_label(confidence),
            }
        )
    return pd.DataFrame(rows)


def get_training_results_for_current_context() -> dict[str, TrainingResult]:
    """Lay ket qua train trong session hien tai."""

    return st.session_state.get("training_results", {})


def get_metrics_by_model(results: dict[str, TrainingResult]) -> dict[str, dict[str, float]]:
    """Rut metric tu ket qua train."""

    return {model_type: result.metrics for model_type, result in results.items()}


def get_metrics_by_split_by_model(
    results: dict[str, TrainingResult],
) -> dict[str, dict[str, dict[str, float]]]:
    """Rut metric Train/Validation/Test tu ket qua train."""

    return {
        model_type: getattr(result, "metrics_by_split", {"test": result.metrics})
        for model_type, result in results.items()
    }


def render_best_model(metrics_by_model: dict[str, dict[str, float]]) -> None:
    """Hien thi model tot nhat dua tren RMSE."""

    if not metrics_by_model:
        return
    best_model = select_best_model(metrics_by_model, primary_metric="RMSE")
    st.metric(
        "Mô hình tốt nhất",
        str(best_model["display_name"]),
        f"RMSE = {format_vnd(best_model['primary_value'])}",
    )


def main() -> None:
    """Khoi chay giao dien Streamlit."""

    st.set_page_config(
        page_title="Dự đoán giá cổ phiếu",
        layout="wide",
    )
    st.title("Dự đoán giá cổ phiếu")

    with st.sidebar:
        st.header("Thiết lập")
        stock_group = st.selectbox("Nhóm ngành", list(STOCK_GROUPS.keys()))
        ticker_options = STOCK_GROUPS[stock_group]
        ticker = st.selectbox(
            "Mã cổ phiếu",
            ticker_options,
            format_func=lambda value: TICKER_LABELS.get(value, value),
        )
        selected_model_label = st.selectbox("Mô hình", [*MODEL_OPTIONS.keys(), COMPARE_ALL_LABEL])
        start_date = st.date_input("Ngày bắt đầu", value=DEFAULT_START_DATE)
        end_date = st.date_input("Ngày kết thúc", value=date.today())
        validation_size = st.slider(
            "Tỷ lệ tập xác thực",
            min_value=0.05,
            max_value=0.3,
            value=DEFAULT_VALIDATION_SIZE,
            step=0.05,
        )
        test_size = st.slider("Tỷ lệ tập kiểm thử", min_value=0.1, max_value=0.4, value=DEFAULT_TEST_SIZE, step=0.05)
        horizon_days = st.slider(
            "Số ngày dự đoán",
            min_value=1,
            max_value=10,
            value=DEFAULT_FORECAST_HORIZON_DAYS,
            step=1,
        )
        signal_threshold = st.slider(
            "Ngưỡng tín hiệu (%)",
            min_value=0.5,
            max_value=10.0,
            value=DEFAULT_SIGNAL_THRESHOLD_PERCENT,
            step=0.5,
        )
        use_adjusted_prices = st.checkbox(
            "Huấn luyện bằng giá đã điều chỉnh",
            value=False,
            help="Dùng Adj Close để điều chỉnh OHLC, giảm nhiễu từ cổ tức/chia tách cổ phiếu.",
        )

        uses_lstm = selected_model_label in (MODEL_DISPLAY_NAMES[MODEL_LSTM], COMPARE_ALL_LABEL)
        if uses_lstm:
            look_back_days = st.slider(
                "Số ngày look-back LSTM",
                min_value=10,
                max_value=120,
                value=DEFAULT_LOOK_BACK_DAYS,
                step=5,
            )
            epochs = st.slider(
                "Số epoch LSTM",
                min_value=1,
                max_value=100,
                value=DEFAULT_LSTM_EPOCHS,
                step=1,
            )
            batch_size = st.selectbox("Kích thước batch", [16, 32, 64], index=[16, 32, 64].index(DEFAULT_BATCH_SIZE))
        else:
            look_back_days = DEFAULT_LOOK_BACK_DAYS
            epochs = DEFAULT_LSTM_EPOCHS
            batch_size = DEFAULT_BATCH_SIZE

        force_refresh = st.checkbox("Cập nhật lại dữ liệu từ Yahoo Finance")
        train_clicked = st.button("Huấn luyện mô hình", type="primary", use_container_width=True)
        predict_clicked = st.button("Dự đoán", use_container_width=True)

    if start_date >= end_date:
        st.error("Ngày bắt đầu phải nhỏ hơn ngày kết thúc.")
        st.stop()

    context_signature = (ticker, start_date.isoformat(), end_date.isoformat(), str(use_adjusted_prices))
    clear_context_state(context_signature)

    try:
        with st.spinner("Đang tải và xử lý dữ liệu..."):
            cleaned_data, training_data, prediction_data = load_pipeline_data(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                force_refresh=force_refresh,
                use_adjusted_prices=use_adjusted_prices,
            )
    except Exception as exc:
        logger.exception("Loi tai/xu ly du lieu")
        st.error(f"Không thể tải hoặc xử lý dữ liệu: {exc}")
        st.stop()

    display_price_data = prediction_data if use_adjusted_prices else cleaned_data
    current_price = float(display_price_data["Close"].iloc[-1])
    risk_alerts, risk_summary = analyze_stock_risks(ticker, cleaned_data)
    prediction_history_table = load_prediction_history(ticker)
    prediction_comparison_table = compare_predictions_with_actual(ticker, display_price_data)
    prediction_history_metrics_table = summarize_prediction_history_metrics(prediction_comparison_table)
    selected_model_types = get_selected_model_types(selected_model_label)

    if validation_size + test_size >= 0.8:
        st.error("Tổng tỷ lệ tập xác thực và tập kiểm thử quá lớn, cần giữ đủ dữ liệu huấn luyện.")
        st.stop()

    if risk_summary.level in {"MEDIUM", "HIGH"}:
        st.warning(
            "Cổ phiếu đang có cảnh báo rủi ro hoặc biến động bất thường. "
            "Hệ thống vẫn dự đoán nhưng tín hiệu chỉ nên dùng để tham khảo."
        )

    if train_clicked:
        try:
            with st.spinner("Đang huấn luyện và dự đoán..."):
                results: dict[str, TrainingResult] = {}
                training_timings: dict[str, float] = {}
                for model_type in selected_model_types:
                    started_at = perf_counter()
                    results[model_type] = train_model(
                        ticker=ticker,
                        model_type=model_type,
                        featured_data=training_data,
                        validation_size=validation_size,
                        test_size=test_size,
                        look_back_days=look_back_days,
                        epochs=epochs,
                        batch_size=batch_size,
                    )
                    training_timings[model_type] = perf_counter() - started_at

                forecasts, signals, forecast_errors, prediction_timings = build_forecasts_and_signals(
                    ticker=ticker,
                    model_types=results.keys(),
                    prediction_data=prediction_data,
                    current_price=current_price,
                    horizon_days=horizon_days,
                    signal_threshold_percent=signal_threshold,
                    risk_summary=risk_summary,
                )
                save_prediction_histories(ticker, current_price, forecasts, signals, risk_summary)
                prediction_history_table = load_prediction_history(ticker)
                prediction_comparison_table = compare_predictions_with_actual(ticker, display_price_data)
                prediction_history_metrics_table = summarize_prediction_history_metrics(prediction_comparison_table)

            st.session_state["training_results"] = results
            st.session_state["forecasts"] = forecasts
            st.session_state["signals"] = signals
            st.session_state["training_timings"] = training_timings
            st.session_state["prediction_timings"] = prediction_timings

            metrics_by_model = get_metrics_by_model(results)
            metrics_by_split_by_model = get_metrics_by_split_by_model(results)
            metrics_report_path = save_metrics_report(ticker, metrics_by_model, metrics_by_split_by_model)
            st.success("Huấn luyện và dự đoán hoàn tất.")
            st.caption(f"Báo cáo chỉ số đánh giá đã lưu: `{metrics_report_path}`")
            for error in forecast_errors:
                st.warning(error)
        except Exception as exc:
            logger.exception("Loi huan luyen model")
            st.error(f"Không thể huấn luyện mô hình: {exc}")

    if predict_clicked:
        with st.spinner("Đang tải mô hình và dự đoán..."):
            forecasts, signals, forecast_errors, prediction_timings = build_forecasts_and_signals(
                ticker=ticker,
                model_types=selected_model_types,
                prediction_data=prediction_data,
                current_price=current_price,
                horizon_days=horizon_days,
                signal_threshold_percent=signal_threshold,
                risk_summary=risk_summary,
            )
            save_prediction_histories(ticker, current_price, forecasts, signals, risk_summary)
            prediction_history_table = load_prediction_history(ticker)
            prediction_comparison_table = compare_predictions_with_actual(ticker, display_price_data)
            prediction_history_metrics_table = summarize_prediction_history_metrics(prediction_comparison_table)
        st.session_state["forecasts"] = forecasts
        st.session_state["signals"] = signals
        st.session_state["prediction_timings"] = prediction_timings
        for error in forecast_errors:
            st.warning(error)
        if forecasts:
            st.success("Dự đoán hoàn tất.")

    training_results = get_training_results_for_current_context()
    metrics_by_model = get_metrics_by_model(training_results)
    metrics_by_split_by_model = get_metrics_by_split_by_model(training_results)
    forecasts = st.session_state.get("forecasts", {})
    signals = st.session_state.get("signals", {})
    training_timings = st.session_state.get("training_timings", {})
    prediction_timings = st.session_state.get("prediction_timings", {})
    active_model_type = get_primary_model_type(selected_model_types, forecasts, training_results)
    feature_table = build_feature_table(prediction_data)
    chart_feature_data = prediction_data.sort_values("Date").tail(1200)

    st.subheader("Bảng điều khiển tổng quan")
    render_dashboard_metrics(
        ticker=ticker,
        current_price=current_price,
        forecasts=forecasts,
        signals=signals,
        metrics_by_model=metrics_by_model,
        active_model_type=active_model_type,
    )

    data_cols = st.columns(5)
    data_cols[0].metric("Số dòng dữ liệu gốc", f"{len(cleaned_data):,}")
    data_cols[1].metric("Số dòng huấn luyện", f"{len(training_data):,}")
    if training_results:
        first_result = next(iter(training_results.values()))
        split_sizes = getattr(first_result, "split_sizes", {})
        data_cols[2].metric("Xác thực/Kiểm thử", f"{split_sizes.get('validation', 0):,}/{split_sizes.get('test', 0):,}")
    else:
        data_cols[2].metric("Xác thực/Kiểm thử", "-")
    data_cols[3].metric("Ngày cuối", display_price_data["Date"].max().date().isoformat())
    data_cols[4].metric("Rủi ro", format_risk_level(risk_summary.level))
    st.caption(
        "Cơ sở giá huấn luyện: "
        + ("Giá đã điều chỉnh từ Adj Close" if use_adjusted_prices else "Giá Close gốc")
    )

    dashboard_tab, technical_tab, feature_tab, prediction_tab, model_tab, history_tab, risk_tab = st.tabs(
        [
            "Tổng quan",
            "Chỉ báo kỹ thuật",
            "Bảng đặc trưng",
            "Kết quả dự đoán",
            "Phân tích mô hình",
            "Lịch sử dự đoán",
            "Phân tích rủi ro",
        ]
    )

    with dashboard_tab:
        with st.expander("Bộ đặc trưng đầu vào của mô hình", expanded=False):
            st.write(", ".join(FEATURE_COLUMNS))
        visible_price_columns = st.multiselect(
            "Bật/tắt giá mở cửa / cao nhất / thấp nhất",
            options=list(PRICE_OVERLAY_COLUMNS),
            default=[],
            format_func=lambda column: DISPLAY_COLUMN_LABELS.get(column, column),
            key="dashboard_price_overlays",
        )
        st.plotly_chart(
            make_dashboard_price_chart(display_price_data, forecasts, visible_price_columns),
            use_container_width=True,
            key="dashboard_price_chart",
        )
        if forecasts:
            st.subheader("Tóm tắt dự đoán")
            st.dataframe(
                localize_columns(round_numeric(build_prediction_summary(forecasts, signals))),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Chưa có giá dự đoán. Hãy bấm Huấn luyện hoặc Dự đoán ở thanh bên.")

    with technical_tab:
        st.caption("Các khung biểu đồ dùng chung trục thời gian; có thể phóng to/kéo trực tiếp trên biểu đồ Plotly.")
        with st.expander("Bật/tắt chỉ báo kỹ thuật", expanded=True):
            indicator_columns = st.columns(3)
            selected_indicators: list[str] = []
            for index, indicator in enumerate(TECHNICAL_INDICATOR_COLUMNS):
                label = DISPLAY_COLUMN_LABELS.get(indicator, indicator)
                if indicator_columns[index % 3].checkbox(label, value=True, key=f"indicator_{indicator}"):
                    selected_indicators.append(indicator)
        st.plotly_chart(
            make_technical_indicator_chart(chart_feature_data, selected_indicators),
            use_container_width=True,
            key="technical_indicator_chart",
        )

    with feature_tab:
        st.subheader("Bảng đặc trưng")
        search_query = st.text_input("Tìm kiếm", placeholder="Nhập ngày, giá trị hoặc tên đặc trưng...", key="feature_search")
        filtered_feature_table = filter_table_by_search(feature_table, search_query)
        st.download_button(
            "Tải CSV",
            data=filtered_feature_table.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{ticker.replace('.', '_')}_features.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("Có thể sắp xếp trực tiếp bằng cách bấm vào tiêu đề cột trong bảng.")
        st.dataframe(
            localize_columns(round_numeric(filtered_feature_table.tail(1000))),
            use_container_width=True,
            hide_index=True,
        )
        st.plotly_chart(
            make_feature_correlation_heatmap(feature_table),
            use_container_width=True,
            key="feature_correlation_heatmap",
        )

    with prediction_tab:
        if forecasts:
            st.subheader("Kết quả dự đoán")
            prediction_result = build_prediction_result_table(training_results, active_model_type)
            if not prediction_result.empty:
                st.dataframe(localize_columns(round_numeric(prediction_result)), use_container_width=True, hide_index=True)
            else:
                st.info(
                    "Chưa có chỉ số thực tế/kiểm thử trong phiên hiện tại. "
                    "Hãy huấn luyện mô hình để xem so sánh giá thực tế và giá dự đoán."
                )
            st.plotly_chart(
                make_forecast_chart(forecasts, current_price),
                use_container_width=True,
                key="prediction_forecast_chart",
            )
            forecast_model = st.selectbox(
                "Mô hình hiển thị dự đoán",
                list(forecasts.keys()),
                format_func=lambda model_type: MODEL_DISPLAY_NAMES.get(model_type, model_type),
                key="forecast_detail_model",
            )
            st.dataframe(
                localize_columns(round_numeric(forecasts[forecast_model])),
                use_container_width=True,
                hide_index=True,
            )
            st.plotly_chart(
                make_trend_chart(forecasts[forecast_model], MODEL_DISPLAY_NAMES[forecast_model]),
                use_container_width=True,
                key=f"prediction_trend_chart_{forecast_model}",
            )
        else:
            st.info("Chưa có kết quả dự đoán. Hãy huấn luyện mô hình hoặc bấm Dự đoán sau khi đã có mô hình.")

        if active_model_type in training_results:
            result = training_results[active_model_type]
            st.subheader("Giá thực tế và giá dự đoán")
            st.plotly_chart(
                make_prediction_chart(
                    result.predictions,
                    f"Giá thực tế và giá dự đoán - {result.display_name}",
                ),
                use_container_width=True,
                key=f"prediction_result_actual_vs_pred_{active_model_type}",
            )

        if signals:
            st.warning(
                "Tín hiệu BUY/SELL/HOLD chỉ mang tính tham khảo trong phạm vi đồ án, "
                "không phải khuyến nghị đầu tư thực tế."
            )
            signal_rows = []
            for model_type, signal_table in signals.items():
                if signal_table.empty:
                    continue
                final_signal = signal_table.iloc[-1]
                signal_rows.append(
                    {
                        "Model": MODEL_DISPLAY_NAMES.get(model_type, model_type),
                        "Tín hiệu": final_signal["signal"],
                        "Xu hướng": final_signal["trend"],
                        "% biến động": final_signal["change_percent"],
                        "Độ mạnh": signal_strength_label(float(final_signal["confidence"])),
                        "Mức rủi ro": format_risk_level(final_signal.get("risk_level", "INFO")),
                        "Cảnh báo rủi ro": final_signal.get("risk_notes", ""),
                        "Gợi ý": final_signal["recommendation"],
                        "Lý do": final_signal["reason"],
                    }
                )
            st.dataframe(
                localize_columns(round_numeric(pd.DataFrame(signal_rows))),
                use_container_width=True,
                hide_index=True,
            )

    with model_tab:
        if metrics_by_model:
            st.subheader("So sánh mô hình")
            render_best_model(metrics_by_model)
            st.caption("Thời gian huấn luyện và thời gian dự đoán được tính theo giây trong phiên Streamlit hiện tại.")
            model_comparison = build_model_comparison_table(training_results, training_timings, prediction_timings)
            st.dataframe(localize_columns(round_numeric(model_comparison)), use_container_width=True, hide_index=True)
            st.plotly_chart(
                make_performance_chart(metrics_by_model),
                use_container_width=True,
                key="model_performance_chart",
            )
            st.plotly_chart(
                make_feature_importance_chart(training_results),
                use_container_width=True,
                key="feature_importance_chart",
            )
            with st.expander("Chi tiết tập huấn luyện / xác thực / kiểm thử theo từng mô hình", expanded=False):
                st.dataframe(
                    localize_columns(round_numeric(build_split_evaluation_table(metrics_by_split_by_model))),
                    use_container_width=True,
                    hide_index=True,
                )
                for result in training_results.values():
                    render_training_result(result)
        else:
            st.info("Chưa có kết quả đánh giá. Hãy huấn luyện mô hình để xem bảng so sánh và biểu đồ hiệu năng.")

    with history_tab:
        st.subheader("Lịch sử dự đoán")
        if prediction_history_table.empty:
            st.info("Chưa có lịch sử dự đoán.")
        else:
            st.dataframe(
                localize_columns(round_numeric(prediction_history_table.tail(200))),
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("So sánh dự đoán với giá thực tế")
        if prediction_comparison_table.empty:
            st.info("Chưa có dữ liệu để so sánh.")
        else:
            if not prediction_history_metrics_table.empty:
                st.caption("Metric tổng hợp từ các dự đoán đã có giá thực tế.")
                st.dataframe(
                    localize_columns(round_numeric(prediction_history_metrics_table)),
                    use_container_width=True,
                    hide_index=True,
                )
            st.dataframe(
                localize_columns(round_numeric(prediction_comparison_table.tail(200))),
                use_container_width=True,
                hide_index=True,
            )

    with risk_tab:
        st.subheader("Phân tích rủi ro")
        st.caption(
            "Yahoo Finance không cung cấp trạng thái chính thức như cảnh báo/kiểm soát/"
            "hạn chế/đình chỉ/hủy niêm yết, nên hệ thống hiển thị cảnh báo suy luận từ dữ liệu có sẵn."
        )
        risk_text = " ".join(
            risk_alerts.get(column, pd.Series(dtype=str)).astype(str).str.lower().str.cat(sep=" ")
            for column in ("Category", "Message")
        )
        risk_cards = {
            "Cảnh báo cổ phiếu": risk_summary.level in {"MEDIUM", "HIGH"},
            "Đình chỉ giao dịch": "dinh chi" in risk_text or "đình chỉ" in risk_text,
            "Hạn chế giao dịch": "han che" in risk_text or "hạn chế" in risk_text,
            "Tăng bất thường": "tang tran" in risk_text or "tăng trần" in risk_text or "volume tang" in risk_text,
            "Giảm bất thường": "giam san" in risk_text or "giảm sàn" in risk_text or "volume giam" in risk_text,
        }
        risk_cols = st.columns(len(risk_cards))
        for index, (label, is_active) in enumerate(risk_cards.items()):
            risk_cols[index].metric(label, "Có" if is_active else "Không")
        if risk_summary.level in {"MEDIUM", "HIGH"}:
            st.error(f"Mức rủi ro tổng hợp: {format_risk_level(risk_summary.level)}")
        elif risk_summary.level == "LOW":
            st.warning(f"Mức rủi ro tổng hợp: {format_risk_level(risk_summary.level)}")
        else:
            st.success(f"Mức rủi ro tổng hợp: {format_risk_level(risk_summary.level)}")
        st.dataframe(
            localize_columns(round_numeric(risk_alerts)),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
