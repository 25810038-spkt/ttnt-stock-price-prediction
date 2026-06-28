# KIẾN TRÚC HẠ TẦNG HỆ THỐNG DỰ ĐOÁN GIÁ CỔ PHIẾU

## 1. Tổng quan hệ thống

Hệ thống dự đoán giá cổ phiếu được xây dựng bằng Python, Streamlit, Scikit-Learn và TensorFlow/Keras. Mục tiêu là tải dữ liệu lịch sử từ Yahoo Finance, xử lý dữ liệu chuỗi thời gian, huấn luyện nhiều mô hình Machine Learning/Deep Learning, đánh giá mô hình, dự đoán giá đóng cửa trong tương lai và sinh tín hiệu BUY/SELL/HOLD mang tính tham khảo.

Dữ liệu đầu vào được lấy từ Yahoo Finance thông qua thư viện `yfinance`. Hệ thống hiện hỗ trợ nhiều nhóm cổ phiếu Việt Nam, không chỉ 03 mã ban đầu.

Các mã đang được cấu hình trong `src/config.py`:

- Nhóm Công nghệ: `FPT.VN`, `CMG.VN`, `VGI.VN`
- Nhóm Ngân hàng: `VCB.VN`, `TCB.VN`, `MBB.VN`, `ACB.VN`, `CTG.VN`, `BID.VN`, `VPB.VN`
- Nhóm Thép - Công nghiệp: `HPG.VN`, `HSG.VN`, `NKG.VN`
- Nhóm Bán lẻ - Tiêu dùng: `MWG.VN`, `FRT.VN`, `PNJ.VN`, `VNM.VN`
- Nhóm Bất động sản - Khu công nghiệp: `KBC.VN`, `IDC.VN`, `KDH.VN`, `NLG.VN`, `VHM.VN`, `VIC.VN`
- Nhóm Năng lượng - Dầu khí: `PVD.VN`, `PVT.VN`, `POW.VN`, `GAS.VN`
- Nhóm Logistics - Cảng biển: `GMD.VN`, `HAH.VN`, `VSC.VN`
- Nhóm Hóa chất - Phân bón: `DCM.VN`, `DPM.VN`, `DGC.VN`
- Nhóm Tài nguyên - Khoáng sản: `MSR.VN`

---

## 2. Kiến trúc tổng thể

```mermaid
flowchart TD
    A[Yahoo Finance] --> B[Data Layer]
    B --> C[Processing Layer]
    C --> D[AI Model Layer]
    C --> E[Risk Analysis Layer]
    D --> F[Evaluation Layer]
    D --> G[Prediction Layer]
    G --> H[Signal Generation Layer]
    E --> H
    H --> I[Prediction History Layer]
    F --> J[UI Layer]
    G --> J
    H --> J
    I --> J
    E --> J
    J --> K[Người dùng]
```

Hệ thống được chia thành các lớp chính:

- `Data Layer`: tải, cập nhật, lưu dữ liệu thô và dữ liệu đã xử lý.
- `Processing Layer`: làm sạch, tạo đặc trưng, chia tập dữ liệu, chuẩn hóa dữ liệu.
- `AI Model Layer`: huấn luyện Linear Regression, Random Forest Regressor và Long Short-Term Memory.
- `Prediction Layer`: load lại model đã train, dự đoán ngày tiếp theo hoặc nhiều ngày tiếp theo.
- `Evaluation Layer`: tính metric, so sánh mô hình, lưu báo cáo.
- `Risk Analysis Layer`: phân tích cảnh báo trạng thái, biến động bất thường và ảnh hưởng giá điều chỉnh.
- `Signal Generation Layer`: sinh tín hiệu BUY/SELL/HOLD kết hợp cảnh báo rủi ro.
- `Prediction History Layer`: lưu lịch sử dự đoán và đối chiếu với giá thực tế khi có dữ liệu mới.
- `UI Layer`: dashboard Streamlit để train, predict, phân tích feature, xem lịch sử và rủi ro.

---

## 3. Bản đồ module source code

| File | Vai trò chính |
|---|---|
| `app.py` | Giao diện Streamlit, điều phối tải dữ liệu, train, predict, hiển thị dashboard, chart, metric, risk và history. |
| `src/config.py` | Cấu hình đường dẫn, danh sách ticker, feature columns, model types, tham số mặc định, helper tạo đường dẫn lưu model/report. |
| `src/data_loader.py` | Tải dữ liệu từ Yahoo Finance bằng `yfinance`, chuẩn hóa DataFrame OHLCV, lưu `data/raw`, lưu `data/processed`. |
| `src/preprocessing.py` | Làm sạch dữ liệu, xử lý missing value bằng forward-fill, chia Train/Validation/Test theo thời gian, chuẩn hóa dữ liệu, tạo sequence LSTM. |
| `src/feature_engineering.py` | Tạo các chỉ báo kỹ thuật, `Target = Close(t+1)` và `TargetDate`. |
| `src/train_model.py` | Huấn luyện Linear Regression, Random Forest Regressor, Long Short-Term Memory; lưu model, scaler, metadata và prediction chart. |
| `src/predict.py` | Tải mô hình đã huấn luyện, dự đoán 1 ngày hoặc dự đoán nhiều ngày bằng cơ chế lặp. |
| `src/evaluate.py` | Tính MAE, MSE, RMSE, R² Score, MAPE; tạo bảng đánh giá; lưu metric CSV và biểu đồ PNG. |
| `src/signal_generator.py` | Sinh tín hiệu BUY/SELL/HOLD, xu hướng UP/DOWN/SIDEWAYS, độ tin cậy và lý do. |
| `src/risk_analysis.py` | Phân tích cảnh báo rủi ro: Adj Close, trạng thái suy luận, tăng trần/giảm sàn, biến động giá, volume đột biến. |
| `src/prediction_history.py` | Lưu lịch sử dự đoán và so sánh dự đoán với giá thực tế khi đã có dữ liệu mới. |
| `cmd_train_test_evaluate.md` | Tài liệu lệnh thủ công để huấn luyện, kiểm thử, đánh giá và dự đoán bằng dòng lệnh. |

---

## 4. Luồng xử lý dữ liệu end-to-end

```mermaid
flowchart TD
    A[Người dùng chọn ticker và khoảng thời gian] --> B[Tải hoặc cập nhật dữ liệu từ Yahoo Finance]
    B --> C[Lưu dữ liệu thô vào data/raw]
    C --> D[Làm sạch OHLCV]
    D --> E[Tạo feature kỹ thuật]
    E --> F[Tạo Target = Close t+1 và TargetDate]
    F --> G[Loại NaN/inf trước train]
    G --> H[Chia Huấn luyện/Xác thực/Kiểm thử theo thời gian]
    H --> I[Học bộ chuẩn hóa trên tập huấn luyện]
    I --> J[Áp dụng chuẩn hóa cho tập xác thực và kiểm thử]
    J --> K[Huấn luyện mô hình]
    K --> L[Đánh giá Train/Validation/Test]
    L --> M[Lưu model, scaler, metadata, metric, chart]
    M --> N[Tải mô hình để dự đoán]
    N --> O[Sinh tín hiệu BUY/SELL/HOLD]
    O --> P[Lưu lịch sử dự đoán]
    P --> Q[Hiển thị trên Streamlit Dashboard]
```

Các ràng buộc chuỗi thời gian:

- Dữ liệu luôn được sắp xếp theo `Date` từ cũ đến mới.
- Không shuffle khi chia dữ liệu.
- Train nằm trước Validation, Validation nằm trước Test.
- Scaler chỉ fit trên Train Set, sau đó transform Validation/Test.
- Không đưa `Date`, `Target`, `TargetDate` vào input model.
- `Target` là giá đóng cửa của ngày giao dịch kế tiếp: `Close(t+1)`.
- `TargetDate` chỉ dùng để hiển thị và đối chiếu, không dùng làm feature.
- Các dòng thiếu sau feature engineering được loại bỏ trước khi train.
- Linear Regression, Random Forest Regressor và Long Short-Term Memory được so sánh trên cùng quy trình chia dữ liệu.

---

## 5. Data Layer

### File triển khai

- `src/data_loader.py`
- `src/config.py`

### Chức năng

- Tải dữ liệu lịch sử cổ phiếu từ Yahoo Finance qua `yfinance`.
- Chuẩn hóa dữ liệu về các cột:
  - `Date`
  - `Open`
  - `High`
  - `Low`
  - `Close`
  - `Volume`
  - `Adj Close` nếu Yahoo Finance cung cấp
- Hỗ trợ cập nhật dữ liệu mới:
  - Nếu file raw chưa có đủ khoảng thời gian được chọn thì hệ thống tải bổ sung.
  - Nếu người dùng bật cập nhật lại dữ liệu thì hệ thống tải mới từ Yahoo Finance.
- Lưu dữ liệu thô:
  - `data/raw/<TICKER>.csv`
- Lưu dữ liệu đã xử lý:
  - `data/processed/<TICKER>_processed.csv`

### Ghi chú

`yfinance` xử lý ngày kết thúc theo dạng exclusive, vì vậy code cộng thêm 1 ngày khi gọi API để lấy đủ dữ liệu đến ngày người dùng chọn.

---

## 6. Processing Layer

### File triển khai

- `src/preprocessing.py`
- `src/feature_engineering.py`

### Làm sạch dữ liệu

`clean_stock_data()` thực hiện:

- Chuẩn hóa cột `Date`.
- Ép kiểu các cột OHLCV về numeric.
- Sắp xếp theo thời gian.
- Xóa duplicate theo `Date`.
- Dùng forward-fill cho OHLCV và `Adj Close` nếu có.
- Không dùng backward-fill để tránh lấy thông tin tương lai lấp cho quá khứ.
- Loại bỏ dòng còn thiếu OHLCV.
- Loại bỏ dòng có `Volume < 0`.

### Feature Engineering

Bộ feature đầu vào hiện tại được khai báo tại `FEATURE_COLUMNS` trong `src/config.py`:

- `Open`
- `High`
- `Low`
- `Close`
- `Volume`
- `MA_5`
- `MA_10`
- `MA_20`
- `EMA_12`
- `EMA_26`
- `RSI_14`
- `MACD`
- `MACD_Signal`
- `MACD_Hist`
- `Daily_Return`
- `Volatility_10`
- `High_Low_Spread`
- `Open_Close_Return`
- `Volume_Change`

Ý nghĩa chính:

- `MA_5`, `MA_10`, `MA_20`: đường trung bình động giúp học xu hướng ngắn và trung hạn.
- `EMA_12`, `EMA_26`: đường trung bình động hàm mũ, phản ứng nhanh hơn với biến động gần đây.
- `RSI_14`: chỉ báo động lượng, hỗ trợ nhận diện vùng tăng/giảm mạnh.
- `MACD`, `MACD_Signal`, `MACD_Hist`: nhóm chỉ báo động lượng và xu hướng.
- `Daily_Return`: tỷ suất thay đổi giá đóng cửa theo ngày.
- `Volatility_10`: độ biến động 10 phiên gần nhất.
- `High_Low_Spread`: biên độ dao động trong ngày, tính bằng `(High - Low) / Close`.
- `Open_Close_Return`: tỷ suất thay đổi từ mở cửa đến đóng cửa, tính bằng `(Close - Open) / Open`.
- `Volume_Change`: tỷ lệ thay đổi khối lượng so với phiên trước.

Sau khi tạo feature:

- `inf` và `-inf` được chuyển thành `NaN`.
- Khi train, hệ thống drop các dòng thiếu feature hoặc thiếu `Target`.
- Khi predict, hệ thống cho phép dòng cuối không có `Target` để dự đoán ngày kế tiếp.

### Chia dữ liệu

`time_series_train_validation_test_split()` chia dữ liệu theo thời gian:

- Train Set: phần đầu chuỗi.
- Validation Set: phần giữa chuỗi.
- Test Set: phần cuối chuỗi.

Tỷ lệ mặc định:

- Validation: `0.1`
- Test: `0.2`

UI cho phép người dùng thay đổi tỷ lệ này trong giới hạn an toàn.

### Chuẩn hóa dữ liệu

- Linear Regression và Random Forest Regressor dùng `StandardScaler`.
- Long Short-Term Memory dùng `MinMaxScaler` cho feature và target.
- Scaler chỉ được fit trên Train Set.
- Validation/Test chỉ được transform bằng scaler đã fit từ Train Set.

---

## 7. AI Model Layer

### File triển khai

- `src/train_model.py`

### Mô hình hỗ trợ

#### Linear Regression

- Dùng `sklearn.linear_model.LinearRegression`.
- Đóng vai trò mô hình baseline.
- Không tinh chỉnh hyperparameter.

#### Random Forest Regressor

- Dùng `sklearn.ensemble.RandomForestRegressor`.
- Có tập candidate cấu hình:
  - `n_estimators=150`, `min_samples_leaf=1`
  - `n_estimators=200`, `min_samples_leaf=2`
  - `n_estimators=300`, `min_samples_leaf=3`
- Chọn cấu hình tốt nhất dựa trên Validation RMSE.
- Lưu `selection_info` vào artifact.

#### Long Short-Term Memory

- Dùng TensorFlow/Keras.
- Input là chuỗi nhiều ngày liên tiếp, mặc định `look_back_days = 60`.
- `shuffle=False` khi train để giữ bản chất chuỗi thời gian.
- Dùng `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`.

Kiến trúc LSTM:

```mermaid
flowchart TD
    A[Input look_back_days x feature_count] --> B[LSTM 64 units]
    B --> C[Dropout 0.2]
    C --> D[Dense 25 ReLU]
    D --> E[Dense 1]
    E --> F[Predicted Close]
```

### Kết quả huấn luyện

Mỗi lần train trả về `TrainingResult`, gồm:

- Đường dẫn model.
- Đường dẫn chart báo cáo.
- Train metrics.
- Validation metrics.
- Test metrics.
- Predictions trên Train/Validation/Test.
- Split sizes.

### Lưu model

Model được lưu theo từng ticker:

```text
models/<TICKER_LABEL>/
├── <TICKER>_linear_regression.pkl
├── <TICKER>_random_forest.pkl
├── <TICKER>_lstm_model.h5
└── <TICKER>_lstm_metadata.pkl
```

Ví dụ:

```text
models/FPT/FPT_VN_linear_regression.pkl
models/FPT/FPT_VN_random_forest.pkl
models/FPT/FPT_VN_lstm_model.h5
models/FPT/FPT_VN_lstm_metadata.pkl
```

---

## 8. Prediction Layer

### File triển khai

- `src/predict.py`

### Chức năng

- Tải mô hình đã huấn luyện từ thư mục `models/<TICKER_LABEL>/`.
- Load scaler và metadata tương ứng.
- Dự đoán giá đóng cửa ngày giao dịch kế tiếp.
- Dự đoán nhiều ngày tiếp theo bằng forecast lặp.
- Tạo bảng forecast gồm:
  - `Step`
  - `Date`
  - `Predicted`
  - `ChangePercent`
  - `StepChangePercent`
  - `Trend`
  - `Model`
  - `ModelType`

### Forecast nhiều ngày

Vì tương lai chưa có Open/High/Low/Volume thật, hệ thống tạo dòng OHLCV ước lượng cho từng bước forecast:

- `Open`: giá đóng cửa của bước trước.
- `Close`: giá dự đoán.
- `High`: lớn hơn giữa giá trước đó và giá dự đoán, cộng biên độ 0.5%.
- `Low`: nhỏ hơn giữa giá trước đó và giá dự đoán, trừ biên độ 0.5%.
- `Volume`: trung bình 5 phiên gần nhất.

Đây là giả định kỹ thuật để có thể tạo lại feature cho bước dự đoán tiếp theo. Sai số có thể tích lũy khi dự đoán nhiều ngày.

---

## 9. Evaluation Layer

### File triển khai

- `src/evaluate.py`

### Chỉ số đánh giá

- `MAE`: sai số tuyệt đối trung bình, cùng đơn vị với giá cổ phiếu.
- `MSE`: sai số bình phương trung bình, đơn vị bình phương của giá.
- `RMSE`: căn bậc hai của MSE, cùng đơn vị với giá cổ phiếu.
- `R² Score`: mức độ mô hình giải thích được biến động dữ liệu.
- `MAPE`: sai số phần trăm tuyệt đối trung bình.

### Chức năng

- Tính metric cho Train/Validation/Test.
- Tạo bảng so sánh các mô hình.
- Chọn mô hình tốt nhất theo RMSE.
- Lưu metric:
  - `reports/<TICKER_LABEL>/metrics/<TICKER>_metrics.csv`
- Lưu chart Actual vs Predicted bằng Matplotlib:
  - `reports/<TICKER_LABEL>/charts/<TICKER>_<MODEL>_prediction.png`

Trong UI, biểu đồ tương tác dùng Plotly. Matplotlib chỉ dùng để sinh file PNG báo cáo.

---

## 10. Risk Analysis Layer

### File triển khai

- `src/risk_analysis.py`

### Vai trò

Risk Analysis Layer cảnh báo các yếu tố có thể làm kết quả dự đoán kém tin cậy hoặc cần người dùng lưu ý trước khi đọc tín hiệu BUY/SELL/HOLD.

### Chức năng

- Kiểm tra chênh lệch giữa `Close` và `Adj Close` để phát hiện ảnh hưởng của cổ tức, chia tách hoặc thưởng cổ phiếu nếu Yahoo Finance cung cấp dữ liệu.
- Kiểm tra trạng thái giao dịch suy luận từ dữ liệu:
  - dữ liệu quá cũ,
  - nhiều phiên volume bằng 0,
  - khả năng cần kiểm tra hạn chế/đình chỉ/hủy niêm yết.
- Phát hiện tăng trần liên tiếp.
- Phát hiện giảm sàn liên tiếp.
- Phát hiện biến động giá bất thường.
- Phát hiện khối lượng giao dịch tăng/giảm đột biến.

### Giới hạn dữ liệu

Yahoo Finance không cung cấp trạng thái chính thức như cảnh báo, kiểm soát, hạn chế giao dịch, đình chỉ giao dịch hoặc hủy niêm yết. Vì vậy các cảnh báo trạng thái trong hệ thống là cảnh báo suy luận từ dữ liệu giá và volume, không thay thế công bố chính thức từ sở giao dịch.

---

## 11. Signal Generation Layer

### File triển khai

- `src/signal_generator.py`

### Vai trò

Sinh tín hiệu hỗ trợ quyết định dựa trên giá hiện tại, giá dự đoán, phần trăm biến động, xu hướng và mức rủi ro.

### Công thức phần trăm biến động

```text
% biến động = ((Giá dự đoán - Giá hiện tại) / Giá hiện tại) * 100%
```

### Quy tắc sinh tín hiệu

- `BUY`: giá dự đoán tăng vượt ngưỡng và xu hướng là `UP`.
- `SELL`: giá dự đoán giảm vượt ngưỡng và xu hướng là `DOWN`.
- `HOLD`: biến động chưa đủ lớn, xu hướng chưa xác nhận hoặc rủi ro làm tín hiệu không đủ tin cậy.

Ngưỡng mặc định:

- Ngưỡng tín hiệu: `2%`
- Ngưỡng xác định xu hướng trung lập: `0.2%`

### Kết hợp rủi ro

- Nếu rủi ro `HIGH` và tín hiệu ban đầu là `BUY`, hệ thống hạ tín hiệu về `HOLD`.
- Nếu rủi ro `MEDIUM` hoặc `HIGH`, lý do tín hiệu sẽ kèm cảnh báo rủi ro.

Tín hiệu BUY/SELL/HOLD chỉ mang tính tham khảo trong phạm vi đồ án, không phải khuyến nghị đầu tư thực tế.

---

## 12. Prediction History Layer

### File triển khai

- `src/prediction_history.py`

### Chức năng

- Lưu lịch sử dự đoán sau mỗi lần Train/Predict.
- Lưu nhiều mốc dự đoán theo từng model.
- Đối chiếu dự đoán với giá thực tế khi `target_date` đã xuất hiện trong dữ liệu mới.
- Tính sai số:
  - `error`
  - `absolute_error`
  - `error_percent`

### Dữ liệu lịch sử

Các cột được lưu:

- `ticker`
- `prediction_date`
- `current_price`
- `predicted_price`
- `target_date`
- `trend`
- `change_percent`
- `signal`
- `model_type`
- `model_name`
- `risk_level`
- `risk_notes`

### Đường dẫn lưu

```text
reports/<TICKER_LABEL>/history/
├── <TICKER>_prediction_history.csv
└── <TICKER>_prediction_comparison.csv
```

---

## 13. UI Layer

### File triển khai

- `app.py`

### Công nghệ

- Streamlit
- Plotly
- Pandas DataFrame UI

Matplotlib không dùng để vẽ trên UI nếu Plotly đáp ứng được. Matplotlib chỉ dùng ở Evaluation Layer để lưu chart PNG trong `reports`.

### Sidebar

Sidebar hiện có:

- Chọn nhóm ngành.
- Chọn mã cổ phiếu.
- Chọn mô hình:
  - Linear Regression
  - Random Forest Regressor
  - Long Short-Term Memory
  - So sánh tất cả
- Chọn ngày bắt đầu và ngày kết thúc.
- Chọn tỷ lệ tập xác thực.
- Chọn tỷ lệ tập kiểm thử.
- Chọn số ngày dự đoán.
- Chọn ngưỡng tín hiệu.
- Cấu hình riêng cho Long Short-Term Memory:
  - look-back days,
  - epochs,
  - batch size.
- Cập nhật lại dữ liệu từ Yahoo Finance.
- Nút Huấn luyện mô hình.
- Nút Dự đoán.

### Dashboard chính

UI được tổ chức dạng dashboard nhiều tab:

#### Tổng quan

- Metric card:
  - mã cổ phiếu,
  - giá hiện tại,
  - giá dự đoán,
  - chênh lệch,
  - % thay đổi,
  - xu hướng,
  - tín hiệu,
  - mô hình,
  - độ chính xác.
- Biểu đồ giá Plotly:
  - giá đóng cửa,
  - giá dự đoán,
  - tùy chọn bật/tắt giá mở cửa, cao nhất, thấp nhất.
- Bảng tóm tắt dự đoán.

#### Chỉ báo kỹ thuật

- Biểu đồ nhiều panel dùng chung trục thời gian:
  - giá và đường trung bình,
  - khối lượng,
  - RSI,
  - MACD,
  - tỷ suất sinh lời,
  - biên độ dao động.
- Checkbox bật/tắt từng chỉ báo.

#### Bảng đặc trưng

- Hiển thị dữ liệu feature.
- Tìm kiếm.
- Sắp xếp trực tiếp bằng DataFrame UI.
- Tải CSV.
- Ma trận tương quan feature bằng Plotly heatmap.

#### Kết quả dự đoán

- Bảng kết quả dự đoán.
- Biểu đồ forecast nhiều ngày.
- Biểu đồ xu hướng biến động.
- Biểu đồ Actual vs Predicted trên test set nếu đã train trong phiên hiện tại.
- Bảng tín hiệu BUY/SELL/HOLD.

#### Phân tích mô hình

- Mô hình tốt nhất theo RMSE.
- Bảng so sánh model:
  - Train RMSE, Validation RMSE, Test RMSE,
  - Train MAE, Validation MAE, Test MAE,
  - Train R², Validation R², Test R²,
  - MAPE,
  - Training Time,
  - Prediction Time.
- Biểu đồ so sánh RMSE, MAE, MAPE, R².
- Feature importance nếu đã train Random Forest Regressor.
- Chi tiết Train/Validation/Test theo từng model.

#### Lịch sử dự đoán

- Bảng lịch sử dự đoán.
- Bảng so sánh dự đoán với giá thực tế.

#### Phân tích rủi ro

- Card trạng thái:
  - cảnh báo cổ phiếu,
  - đình chỉ giao dịch,
  - hạn chế giao dịch,
  - tăng bất thường,
  - giảm bất thường.
- Bảng cảnh báo rủi ro chi tiết.

---

## 14. Cấu trúc thư mục đã triển khai

```text
ttnt-stock-price-prediction/
│
├── app.py
├── README.md
├── requirements.txt
├── cmd_train_test_evaluate.md
├── kien_truc_ha_tang_du_doan_gia_co_phieu.md
│
├── data/
│   ├── raw/
│   │   └── <TICKER>.csv
│   └── processed/
│       └── <TICKER>_processed.csv
│
├── models/
│   └── <TICKER_LABEL>/
│       ├── <TICKER>_linear_regression.pkl
│       ├── <TICKER>_random_forest.pkl
│       ├── <TICKER>_lstm_model.h5
│       └── <TICKER>_lstm_metadata.pkl
│
├── reports/
│   └── <TICKER_LABEL>/
│       ├── charts/
│       │   └── <TICKER>_<MODEL>_prediction.png
│       ├── metrics/
│       │   └── <TICKER>_metrics.csv
│       └── history/
│           ├── <TICKER>_prediction_history.csv
│           └── <TICKER>_prediction_comparison.csv
│
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_loader.py
    ├── preprocessing.py
    ├── feature_engineering.py
    ├── train_model.py
    ├── predict.py
    ├── evaluate.py
    ├── risk_analysis.py
    ├── prediction_history.py
    └── signal_generator.py
```

`<TICKER_LABEL>` là nhãn thư mục ngắn theo mã cổ phiếu. Ví dụ `FPT.VN` được lưu vào `models/FPT/` và `reports/FPT/`.

---

## 15. Luồng huấn luyện

```mermaid
flowchart TD
    A[Dữ liệu đã tạo đặc trưng] --> B[Loại dòng thiếu feature và Target]
    B --> C[Huấn luyện/Xác thực/Kiểm thử theo thời gian]
    C --> D[Học bộ chuẩn hóa trên tập huấn luyện]
    D --> E[Áp dụng chuẩn hóa cho tập xác thực và kiểm thử]
    E --> F{Loại mô hình}
    F --> G[Linear Regression]
    F --> H[Random Forest chọn bằng Validation RMSE]
    F --> I[Long Short-Term Memory sequence]
    G --> J[Tính Train/Validation/Test metrics]
    H --> J
    I --> J
    J --> K[Lưu mô hình và bộ chuẩn hóa]
    K --> L[Lưu biểu đồ và báo cáo chỉ số]
```

---

## 16. Luồng dự đoán và sinh tín hiệu

```mermaid
flowchart TD
    A[Người dùng bấm Dự đoán] --> B[Tải mô hình đã huấn luyện]
    B --> C[Tạo đặc trưng từ dữ liệu mới nhất]
    C --> D[Dự đoán Close ngày kế tiếp]
    D --> E{Forecast nhiều ngày?}
    E -->|Có| F[Tạo OHLCV ước lượng cho bước tiếp theo]
    F --> C
    E -->|Hoàn tất| G[Tạo bảng dự đoán]
    G --> H[Phân tích rủi ro]
    H --> I[Sinh tín hiệu BUY/SELL/HOLD]
    I --> J[Lưu lịch sử dự đoán]
    J --> K[Hiển thị bảng điều khiển]
```

---

## 17. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ | Python 3.11+ |
| Xử lý dữ liệu | Pandas, NumPy |
| Nguồn dữ liệu | Yahoo Finance, yfinance |
| Machine Learning | Scikit-Learn |
| Deep Learning | TensorFlow, Keras |
| Chuẩn hóa/Lưu model | StandardScaler, MinMaxScaler, Joblib |
| UI | Streamlit |
| Biểu đồ UI | Plotly |
| Biểu đồ báo cáo PNG | Matplotlib |
| Lưu dữ liệu | CSV |

---

## 18. Các giả định kỹ thuật

- Yahoo Finance là nguồn dữ liệu chính, vì vậy hệ thống phụ thuộc vào độ sẵn có và độ chính xác của dữ liệu Yahoo Finance.
- Trạng thái cảnh báo/kiểm soát/hạn chế/đình chỉ/hủy niêm yết không có nguồn chính thức trong Yahoo Finance; hệ thống chỉ suy luận từ độ mới dữ liệu và volume.
- Dự đoán nhiều ngày dùng OHLCV ước lượng cho tương lai, nên sai số có thể tích lũy.
- RMSE được dùng làm chỉ số chính để chọn mô hình tốt nhất vì cùng đơn vị với giá cổ phiếu.
- BUY/SELL/HOLD chỉ là tín hiệu tham khảo cho đồ án, không phải khuyến nghị đầu tư.

---

## 19. Hướng mở rộng

- Bổ sung dữ liệu từ nguồn chính thức như HOSE/HNX/UPCoM hoặc nhà cung cấp dữ liệu tài chính đáng tin cậy.
- Bổ sung trạng thái cổ phiếu chính thức: cảnh báo, kiểm soát, hạn chế, đình chỉ, hủy niêm yết.
- Bổ sung thêm chỉ báo kỹ thuật:
  - Bollinger Bands,
  - Stochastic Oscillator,
  - ATR,
  - OBV,
  - ADX.
- Thêm backtesting chiến lược BUY/SELL/HOLD.
- Thêm cảnh báo tự động qua Email, Telegram hoặc SMS.
- Tự động retrain model theo lịch.
- Lưu experiment tracking cho từng lần train.
- Thêm API backend riêng nếu cần tách Streamlit UI khỏi xử lý model.
- Đóng gói Docker để triển khai dễ hơn.
