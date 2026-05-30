"""Streamlit UI cho he thong du doan gia co phieu."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LOOK_BACK_DAYS,
    DEFAULT_LSTM_EPOCHS,
    DEFAULT_START_DATE,
    DEFAULT_TEST_SIZE,
    MODEL_DISPLAY_NAMES,
    MODEL_LINEAR_REGRESSION,
    MODEL_LSTM,
    MODEL_RANDOM_FOREST,
    SUPPORTED_TICKERS,
    configure_logging,
    ensure_directories,
)
from src.data_loader import load_or_update_stock_data, save_processed_data
from src.evaluate import build_evaluation_table, save_metrics_report
from src.feature_engineering import prepare_model_data
from src.predict import predict_next_close
from src.preprocessing import clean_stock_data
from src.train_model import TrainingResult, train_model, train_multiple_models


configure_logging()
ensure_directories()
logger = logging.getLogger(__name__)

MODEL_OPTIONS = {
    MODEL_DISPLAY_NAMES[MODEL_LINEAR_REGRESSION]: MODEL_LINEAR_REGRESSION,
    MODEL_DISPLAY_NAMES[MODEL_RANDOM_FOREST]: MODEL_RANDOM_FOREST,
    MODEL_DISPLAY_NAMES[MODEL_LSTM]: MODEL_LSTM,
}
COMPARE_ALL_LABEL = "So sánh tất cả"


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
            name="OHLC",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Close"],
            mode="lines",
            name="Close",
            line={"width": 1.8, "color": "#2563eb"},
        )
    )
    figure.update_layout(
        title=f"Giá thực tế - {ticker}",
        xaxis_title="Ngày",
        yaxis_title="Giá đóng cửa",
        height=480,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        xaxis_rangeslider_visible=False,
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
        )
    )
    figure.add_trace(
        go.Scatter(
            x=predictions["Date"],
            y=predictions["Predicted"],
            mode="lines",
            name="Giá dự đoán",
            line={"width": 2, "color": "#dc2626"},
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="Ngày",
        yaxis_title="Giá đóng cửa",
        height=460,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        hovermode="x unified",
    )
    return figure


def render_training_result(result: TrainingResult) -> None:
    """Hien thi metric, bieu do va mau du doan cua mot model."""

    st.subheader(result.display_name)
    st.caption(f"Model đã lưu: `{result.model_path}`")
    metrics_table = build_evaluation_table({result.model_type: result.metrics})
    st.dataframe(metrics_table.round(4), use_container_width=True, hide_index=True)
    st.plotly_chart(
        make_prediction_chart(
            result.predictions,
            f"Giá thực tế và giá dự đoán - {result.display_name}",
        ),
        use_container_width=True,
    )
    st.dataframe(result.predictions.tail(20).round(4), use_container_width=True, hide_index=True)


def main() -> None:
    """Khoi chay giao dien Streamlit."""

    st.set_page_config(
        page_title="Dự đoán giá cổ phiếu",
        layout="wide",
    )
    st.title("Dự đoán giá cổ phiếu")

    with st.sidebar:
        st.header("Thiết lập")
        ticker = st.selectbox("Mã cổ phiếu", SUPPORTED_TICKERS)
        selected_model_label = st.selectbox("Mô hình", [*MODEL_OPTIONS.keys(), COMPARE_ALL_LABEL])
        start_date = st.date_input("Ngày bắt đầu", value=DEFAULT_START_DATE)
        end_date = st.date_input("Ngày kết thúc", value=date.today())
        test_size = st.slider("Tỷ lệ test", min_value=0.1, max_value=0.4, value=DEFAULT_TEST_SIZE, step=0.05)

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
                "Epochs LSTM",
                min_value=1,
                max_value=100,
                value=DEFAULT_LSTM_EPOCHS,
                step=1,
            )
            batch_size = st.selectbox("Batch size", [16, 32, 64], index=[16, 32, 64].index(DEFAULT_BATCH_SIZE))
        else:
            look_back_days = DEFAULT_LOOK_BACK_DAYS
            epochs = DEFAULT_LSTM_EPOCHS
            batch_size = DEFAULT_BATCH_SIZE

        force_refresh = st.checkbox("Cập nhật lại dữ liệu từ Yahoo Finance")
        train_clicked = st.button("Train model", type="primary", use_container_width=True)
        predict_clicked = st.button("Predict", use_container_width=True)

    if start_date >= end_date:
        st.error("Ngày bắt đầu phải nhỏ hơn ngày kết thúc.")
        st.stop()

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

    summary_cols = st.columns(4)
    summary_cols[0].metric("Số dòng raw", f"{len(cleaned_data):,}")
    summary_cols[1].metric("Số dòng train", f"{len(training_data):,}")
    summary_cols[2].metric("Ngày đầu", cleaned_data["Date"].min().date().isoformat())
    summary_cols[3].metric("Ngày cuối", cleaned_data["Date"].max().date().isoformat())

    st.plotly_chart(make_price_chart(cleaned_data, ticker), use_container_width=True)

    if train_clicked:
        try:
            with st.spinner("Đang huấn luyện model..."):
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
                    model_type = MODEL_OPTIONS[selected_model_label]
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

            metrics_by_model = {model_type: result.metrics for model_type, result in results.items()}
            save_metrics_report(ticker, metrics_by_model)
            st.success("Huấn luyện hoàn tất.")
            st.subheader("Bảng so sánh mô hình")
            st.dataframe(build_evaluation_table(metrics_by_model).round(4), use_container_width=True, hide_index=True)

            for result in results.values():
                render_training_result(result)
        except Exception as exc:
            logger.exception("Loi huan luyen model")
            st.error(f"Không thể huấn luyện model: {exc}")

    if predict_clicked:
        model_types = list(MODEL_OPTIONS.values()) if selected_model_label == COMPARE_ALL_LABEL else [
            MODEL_OPTIONS[selected_model_label]
        ]
        prediction_rows = []
        for model_type in model_types:
            try:
                prediction = predict_next_close(ticker, model_type, prediction_data)
                prediction_rows.append(
                    {
                        "Model": prediction.display_name,
                        "Ngày dự đoán": prediction.target_date.date().isoformat(),
                        "Giá dự đoán": prediction.predicted_close,
                        "File model": str(prediction.model_path),
                    }
                )
            except FileNotFoundError as exc:
                st.warning(f"{MODEL_DISPLAY_NAMES[model_type]} chưa có model đã train. {exc}")
            except Exception as exc:
                logger.exception("Loi predict model %s", model_type)
                st.error(f"Không thể predict bằng {MODEL_DISPLAY_NAMES[model_type]}: {exc}")

        if prediction_rows:
            st.subheader("Dự đoán giá đóng cửa kế tiếp")
            st.dataframe(pd.DataFrame(prediction_rows).round(4), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
