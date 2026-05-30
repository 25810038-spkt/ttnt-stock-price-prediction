# Hệ thống dự đoán giá cổ phiếu

Dự án triển khai hệ thống dự đoán giá cổ phiếu theo tài liệu `kien_truc_ha_tang_du_doan_gia_co_phieu.md`. Hệ thống dùng dữ liệu lịch sử từ Yahoo Finance thông qua `yfinance`, hỗ trợ tối thiểu các mã `FPT.VN`, `HPG.VN`, `VNM.VN`, và cung cấp giao diện Streamlit để train, đánh giá, so sánh và dự đoán.

## Cài đặt

Yêu cầu Python 3.11+.

```bash
pip install -r requirements.txt
```

## Chạy ứng dụng

```bash
streamlit run app.py
```

Sau khi chạy, mở địa chỉ Streamlit hiển thị trong terminal, thường là `http://localhost:8501`.

## Kiến trúc

Dự án được chia theo các layer trong tài liệu thiết kế:

```text
app.py                         # UI Layer - Streamlit
data/raw/                      # CSV dữ liệu raw tải từ Yahoo Finance
data/processed/                # CSV dữ liệu đã feature engineering
models/                        # Model và metadata/scaler đã train
reports/charts/                # Biểu đồ và bảng metric xuất ra file
src/config.py                  # Cấu hình đường dẫn, ticker, model type
src/data_loader.py             # Data Layer
src/preprocessing.py           # Processing Layer - cleaning/split/scale
src/feature_engineering.py     # Processing Layer - MA, RSI, MACD, return
src/train_model.py             # AI Model Layer - train và lưu model
src/predict.py                 # AI Model Layer - load model và predict
src/evaluate.py                # Evaluation Layer - metric và biểu đồ
```

`app.py` chỉ điều phối UI và gọi các module trong `src`, không dồn toàn bộ logic vào một file.

## Luồng dữ liệu

1. Người dùng chọn mã cổ phiếu, khoảng thời gian và mô hình trên Streamlit.
2. `src/data_loader.py` tải dữ liệu từ Yahoo Finance bằng `yfinance`.
3. Dữ liệu raw được lưu tại `data/raw/{TICKER}.csv`.
4. `src/preprocessing.py` làm sạch dữ liệu, chuẩn hóa kiểu ngày, xử lý thiếu và loại dòng lỗi.
5. `src/feature_engineering.py` tạo các feature kỹ thuật: `MA_5`, `MA_10`, `MA_20`, `RSI_14`, `MACD`, `MACD_Signal`, `MACD_Hist`, `Daily_Return`.
6. Target là giá `Close` của ngày giao dịch kế tiếp.
7. Dữ liệu được chia train/test theo thứ tự thời gian, không shuffle.
8. Model được train trong `src/train_model.py`, metric được tính trong `src/evaluate.py`.
9. Model được lưu trong `models/` và có thể load lại bằng `src/predict.py`.
10. Streamlit hiển thị giá thực tế, giá dự đoán, bảng đánh giá và biểu đồ Plotly.

## Mô hình

### Linear Regression

Mô hình hồi quy tuyến tính dùng làm baseline. Feature được chuẩn hóa bằng `StandardScaler`, sau đó train bằng `sklearn.linear_model.LinearRegression`.

### Random Forest Regressor

Mô hình ensemble gồm nhiều cây quyết định, phù hợp để học quan hệ phi tuyến giữa các chỉ báo kỹ thuật và giá ngày kế tiếp. Triển khai bằng `sklearn.ensemble.RandomForestRegressor`.

### LSTM

Mô hình deep learning cho chuỗi thời gian, triển khai bằng TensorFlow/Keras. Kiến trúc:

```text
Input Sequence -> LSTM(64) -> Dropout(0.2) -> Dense(25) -> Dense(1)
```

Feature và target của LSTM được scale bằng `MinMaxScaler`. Model lưu dạng `.h5`, metadata và scaler lưu bằng `joblib`.

## Chỉ số đánh giá

- `MAE`: sai số tuyệt đối trung bình.
- `MSE`: sai số bình phương trung bình.
- `RMSE`: căn bậc hai của MSE, cùng đơn vị với giá.
- `R2 Score`: mức độ mô hình giải thích được biến động dữ liệu.
- `MAPE`: sai số phần trăm tuyệt đối trung bình.

Các mô hình được so sánh trên cùng tập test theo thời gian để tránh rò rỉ dữ liệu tương lai.

## Cập nhật dữ liệu

Trong giao diện Streamlit, bật tùy chọn `Cập nhật lại dữ liệu từ Yahoo Finance` trước khi train hoặc predict để tải lại dữ liệu mới. Nếu không bật, hệ thống sẽ dùng file raw đã lưu khi khoảng ngày yêu cầu đã có đủ dữ liệu.

## Giả định triển khai

- Tài liệu chưa chỉ rõ target dự đoán là cùng ngày hay ngày kế tiếp. Dự án dùng `Close` của ngày giao dịch kế tiếp làm target để tránh mô hình học trực tiếp `Close` cùng ngày.
- Tài liệu chưa chỉ rõ cửa sổ MA. Dự án dùng `MA_5`, `MA_10`, `MA_20`.
- Tài liệu chưa chỉ rõ tham số RSI/MACD. Dự án dùng RSI 14 ngày, MACD chuẩn 12/26/9.
- Tài liệu chưa chỉ rõ tỷ lệ train/test. Mặc định là 80/20 theo thứ tự thời gian và có thể chỉnh trong UI.
- Tài liệu chưa chỉ rõ look-back LSTM. Mặc định là 60 ngày và có thể chỉnh trong UI.
- Ngày dự đoán kế tiếp được ước lượng bằng ngày làm việc kế tiếp (`pandas.tseries.offsets.BDay`), chưa xử lý riêng lịch nghỉ lễ Việt Nam.
- Model được lưu theo từng mã cổ phiếu, ví dụ `models/FPT_VN_linear_regression.pkl`, để tránh ghi đè khi train nhiều ticker.

## Gợi ý cải thiện

- Thêm lịch giao dịch và ngày nghỉ lễ của HOSE/HNX/UPCOM.
- Bổ sung backtesting rolling window.
- Lưu lịch sử dự đoán vào database.
- Tự động retrain theo lịch.
- Thêm model như XGBoost, GRU, Transformer.
- Bổ sung unit test và pipeline CI.
- Deploy lên cloud hoặc nội bộ khoa/trường.

