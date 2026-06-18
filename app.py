"""Streamlit UI cho he thong du doan gia co phieu."""

from __future__ import annotations

import importlib
import logging
from datetime import date
from typing import Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import src.config as config
import src.data_loader as data_loader
import src.evaluate as evaluate
import src.feature_engineering as feature_engineering
import src.predict as predict
import src.preprocessing as preprocessing
import src.signal_generator as signal_generator
import src.train_model as train_model_module


config = importlib.reload(config)
data_loader = importlib.reload(data_loader)
evaluate = importlib.reload(evaluate)
feature_engineering = importlib.reload(feature_engineering)
preprocessing = importlib.reload(preprocessing)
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
save_metrics_report = evaluate.save_metrics_report
select_best_model = evaluate.select_best_model
prepare_model_data = feature_engineering.prepare_model_data
forecast_future_closes = predict.forecast_future_closes
clean_stock_data = preprocessing.clean_stock_data
generate_signals_from_forecast = signal_generator.generate_signals_from_forecast
signal_strength_label = signal_generator.signal_strength_label
TrainingResult = train_model_module.TrainingResult
train_model = train_model_module.train_model
train_multiple_models = train_model_module.train_multiple_models

configure_logging()
ensure_directories()
logger = logging.getLogger(__name__)

MODEL_OPTIONS = {
    MODEL_DISPLAY_NAMES[MODEL_LINEAR_REGRESSION]: MODEL_LINEAR_REGRESSION,
    MODEL_DISPLAY_NAMES[MODEL_RANDOM_FOREST]: MODEL_RANDOM_FOREST,
    MODEL_DISPLAY_NAMES[MODEL_LSTM]: MODEL_LSTM,
}
COMPARE_ALL_LABEL = "So sánh tất cả"
STATE_KEYS = ("training_results", "forecasts", "signals")
DISPLAY_COLUMN_LABELS = {
    "Model": "Mô hình",
    "ModelType": "Loại mô hình",
    "Date": "Ngày",
    "Open": "Giá mở cửa",
    "High": "Giá cao nhất",
    "Low": "Giá thấp nhất",
    "Close": "Giá đóng cửa",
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
    "MAE": "MAE (VND)",
    "MSE": "MSE (VND²)",
    "RMSE": "RMSE (VND)",
    "R2 Score": "R² Score",
    "MAPE": "MAPE (%)",
}
VND_VALUE_COLUMNS = {
    "Open",
    "High",
    "Low",
    "Close",
    "Target",
    "Actual",
    "Predicted",
    "Error",
    "current_price",
    "predicted_price",
    "Giá ngày tới",
    "Giá mốc cuối",
}
METRIC_INTEGER_COLUMNS = {"MAE", "MSE", "RMSE"}
METRIC_DECIMAL_COLUMNS = {"R2 Score", "MAPE"}


def load_pipeline_data(
    ticker: str,
    start_date: date,
    end_date: date,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tai data, lam sach va tao feature cho train/predict."""

    raw_data = load_or_update_stock_data(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        force_refresh=force_refresh,
    )
    cleaned_data = clean_stock_data(raw_data)
    training_data = prepare_model_data(cleaned_data, drop_missing_target=True)
    prediction_data = prepare_model_data(cleaned_data, drop_missing_target=False)
    save_processed_data(ticker, training_data)
    return cleaned_data, training_data, prediction_data


def clear_context_state(context_signature: tuple[str, str, str]) -> None:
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


def render_training_result(result: TrainingResult) -> None:
    """Hien thi metric, bieu do va mau du doan cua mot model."""

    st.subheader(result.display_name)
    st.caption(f"Mô hình đã lưu: `{result.model_path}`")
    prediction_chart_path = getattr(result, "prediction_chart_path", None)
    if prediction_chart_path:
        st.caption(f"Biểu đồ report đã lưu: `{prediction_chart_path}`")
    metrics_table = build_evaluation_table({result.model_type: result.metrics})
    st.dataframe(localize_columns(round_numeric(metrics_table)), use_container_width=True, hide_index=True)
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
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], list[str]]:
    """Du doan nhieu ngay va sinh tin hieu cho tung model."""

    forecasts: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    for model_type in model_types:
        try:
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
            )
            forecasts[model_type] = forecast
            signals[model_type] = signal_table
        except FileNotFoundError as exc:
            errors.append(f"{MODEL_DISPLAY_NAMES[model_type]} chưa có model đã train: {exc}")
        except Exception as exc:
            logger.exception("Loi du doan model %s", model_type)
            errors.append(f"{MODEL_DISPLAY_NAMES[model_type]} lỗi dự đoán: {exc}")

    return forecasts, signals, errors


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
        test_size = st.slider("Tỷ lệ test", min_value=0.1, max_value=0.4, value=DEFAULT_TEST_SIZE, step=0.05)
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

    context_signature = (ticker, start_date.isoformat(), end_date.isoformat())
    clear_context_state(context_signature)

    try:
        with st.spinner("Đang tải và xử lý dữ liệu..."):
            cleaned_data, training_data, prediction_data = load_pipeline_data(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                force_refresh=force_refresh,
            )
    except Exception as exc:
        logger.exception("Loi tai/xu ly du lieu")
        st.error(f"Không thể tải hoặc xử lý dữ liệu: {exc}")
        st.stop()

    current_price = float(cleaned_data["Close"].iloc[-1])
    selected_model_types = get_selected_model_types(selected_model_label)

    if train_clicked:
        try:
            with st.spinner("Đang huấn luyện và dự đoán..."):
                if selected_model_label == COMPARE_ALL_LABEL:
                    results = train_multiple_models(
                        ticker=ticker,
                        featured_data=training_data,
                        test_size=test_size,
                        look_back_days=look_back_days,
                        epochs=epochs,
                        batch_size=batch_size,
                    )
                else:
                    model_type = selected_model_types[0]
                    result = train_model(
                        ticker=ticker,
                        model_type=model_type,
                        featured_data=training_data,
                        test_size=test_size,
                        look_back_days=look_back_days,
                        epochs=epochs,
                        batch_size=batch_size,
                    )
                    results = {model_type: result}

                forecasts, signals, forecast_errors = build_forecasts_and_signals(
                    ticker=ticker,
                    model_types=results.keys(),
                    prediction_data=prediction_data,
                    current_price=current_price,
                    horizon_days=horizon_days,
                    signal_threshold_percent=signal_threshold,
                )

            st.session_state["training_results"] = results
            st.session_state["forecasts"] = forecasts
            st.session_state["signals"] = signals

            metrics_by_model = get_metrics_by_model(results)
            metrics_report_path = save_metrics_report(ticker, metrics_by_model)
            st.success("Huấn luyện và dự đoán hoàn tất.")
            st.caption(f"Báo cáo metric đã lưu: `{metrics_report_path}`")
            for error in forecast_errors:
                st.warning(error)
        except Exception as exc:
            logger.exception("Loi huan luyen model")
            st.error(f"Không thể huấn luyện model: {exc}")

    if predict_clicked:
        with st.spinner("Đang load model và dự đoán..."):
            forecasts, signals, forecast_errors = build_forecasts_and_signals(
                ticker=ticker,
                model_types=selected_model_types,
                prediction_data=prediction_data,
                current_price=current_price,
                horizon_days=horizon_days,
                signal_threshold_percent=signal_threshold,
            )
        st.session_state["forecasts"] = forecasts
        st.session_state["signals"] = signals
        for error in forecast_errors:
            st.warning(error)
        if forecasts:
            st.success("Dự đoán hoàn tất.")

    training_results = get_training_results_for_current_context()
    metrics_by_model = get_metrics_by_model(training_results)
    forecasts = st.session_state.get("forecasts", {})
    signals = st.session_state.get("signals", {})

    summary_cols = st.columns(4)
    summary_cols[0].metric("Số dòng raw", f"{len(cleaned_data):,}")
    summary_cols[1].metric("Số dòng train", f"{len(training_data):,}")
    summary_cols[2].metric("Giá hiện tại", format_vnd(current_price))
    summary_cols[3].metric("Ngày cuối", cleaned_data["Date"].max().date().isoformat())

    overview_tab, prediction_tab, analysis_tab, decision_tab, display_tab = st.tabs(
        ["Tổng quan", "Dự đoán", "Phân tích", "Quyết định", "Hiển thị"]
    )

    with overview_tab:
        st.plotly_chart(
            make_price_chart(cleaned_data, ticker),
            use_container_width=True,
            key="overview_price_chart",
        )
        st.dataframe(
            localize_columns(round_numeric(cleaned_data.tail(20))),
            use_container_width=True,
            hide_index=True,
        )

    with prediction_tab:
        if forecasts:
            summary = build_prediction_summary(forecasts, signals)
            st.dataframe(localize_columns(round_numeric(summary)), use_container_width=True, hide_index=True)
            st.plotly_chart(
                make_forecast_chart(forecasts, current_price),
                use_container_width=True,
                key="prediction_forecast_chart",
            )
            forecast_model = st.selectbox(
                "Chi tiết dự đoán",
                list(forecasts.keys()),
                format_func=lambda model_type: MODEL_DISPLAY_NAMES.get(model_type, model_type),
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

    with analysis_tab:
        if metrics_by_model:
            st.subheader("Bảng so sánh mô hình")
            render_best_model(metrics_by_model)
            st.dataframe(
                localize_columns(round_numeric(build_evaluation_table(metrics_by_model))),
                use_container_width=True,
                hide_index=True,
            )
            st.plotly_chart(
                make_metric_chart(metrics_by_model),
                use_container_width=True,
                key="analysis_metric_chart",
            )
            for result in training_results.values():
                render_training_result(result)
        else:
            st.info("Chưa có kết quả đánh giá. Hãy train model để so sánh MAE, MSE, RMSE, R2 và MAPE.")

    with decision_tab:
        if signals:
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
                        "Gợi ý": final_signal["recommendation"],
                        "Lý do": final_signal["reason"],
                    }
                )
            st.dataframe(
                localize_columns(round_numeric(pd.DataFrame(signal_rows))),
                use_container_width=True,
                hide_index=True,
            )

            signal_model = st.selectbox(
                "Chi tiết tín hiệu",
                list(signals.keys()),
                format_func=lambda model_type: MODEL_DISPLAY_NAMES.get(model_type, model_type),
            )
            st.dataframe(
                localize_columns(round_numeric(signals[signal_model])),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Chưa có tín hiệu BUY/SELL/HOLD. Hãy chạy dự đoán trước.")

    with display_tab:
        st.plotly_chart(
            make_price_chart(cleaned_data, ticker),
            use_container_width=True,
            key="display_price_chart",
        )
        if forecasts:
            st.plotly_chart(
                make_forecast_chart(forecasts, current_price),
                use_container_width=True,
                key="display_forecast_chart",
            )
        if metrics_by_model:
            st.plotly_chart(
                make_metric_chart(metrics_by_model),
                use_container_width=True,
                key="display_metric_chart",
            )


if __name__ == "__main__":
    main()
