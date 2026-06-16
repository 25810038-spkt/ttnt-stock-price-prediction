# KIẾN TRÚC HẠ TẦNG HỆ THỐNG DỰ ĐOÁN GIÁ CỔ PHIẾU

## 1. Tổng quan hệ thống

Hệ thống được xây dựng nhằm dự đoán giá cổ phiếu dựa trên dữ liệu lịch sử giao dịch bằng các mô hình Machine Learning và Deep Learning.

Hệ thống dự kiến hỗ trợ dự đoán cho 03 mã cổ phiếu trên thị trường chứng khoán Việt Nam. Dữ liệu đầu vào được thu thập từ Yahoo Finance thông qua thư viện `yfinance`.

---

## 2. Kiến trúc tổng thể hệ thống

```mermaid
flowchart TD
    A[Yahoo Finance] --> B[Data Layer]
    B --> C[Processing Layer]
    C --> D[AI Model Layer]
    D --> E[Evaluation Layer]
    D --> F[Signal Generation Layer]
    E --> G[UI Layer]
    F --> G
    G --> H[Người dùng]
```

---

## 3. Luồng xử lý dữ liệu

```mermaid
flowchart TD
    A[Thu thập dữ liệu cổ phiếu] --> B[Lưu dữ liệu thô]
    B --> C[Làm sạch dữ liệu]
    C --> D[Tạo đặc trưng kỹ thuật]
    D --> E[Tạo Target và TargetDate]
    E --> F[Loại bỏ dữ liệu thiếu]
    F --> G[Chia Train/Test theo thời gian]
    G --> H[Chuẩn hóa dữ liệu]
    H --> I[Huấn luyện mô hình]
    I --> J[Đánh giá mô hình]
    J --> K[Dự đoán giá cổ phiếu]
    K --> L[Sinh tín hiệu BUY/SELL/HOLD]
    L --> M[Hiển thị kết quả trên giao diện]
```

---

## 4. Data Layer

### Vai trò

Data Layer chịu trách nhiệm thu thập, lưu trữ và quản lý dữ liệu đầu vào cho toàn bộ hệ thống.

### Chức năng

- Thu thập dữ liệu lịch sử giá cổ phiếu.
- Hỗ trợ thu thập dữ liệu theo mã cổ phiếu.
- Lưu trữ dữ liệu thô ở dạng CSV.
- Cung cấp dữ liệu đầu vào cho tầng xử lý.

### Nguồn dữ liệu

- Yahoo Finance
- Thư viện `yfinance`

### Dữ liệu sử dụng

- Date
- Open
- High
- Low
- Close
- Volume

### Công nghệ

- Python
- yfinance
- pandas
- CSV

---

## 5. Processing Layer

### Vai trò

Processing Layer xử lý dữ liệu thô thành dữ liệu phù hợp để đưa vào các mô hình dự đoán.

### Chức năng

- Làm sạch dữ liệu.
- Xử lý dữ liệu thiếu.
- Chuẩn hóa dữ liệu.
- Tạo đặc trưng mới.
- Chia dữ liệu thành tập Train/Test.
- Tạo dữ liệu chuỗi thời gian cho mô hình LSTM.

### Feature Engineering dự kiến

- Moving Average (MA)
- RSI
- MACD
- Daily Return

### Luồng xử lý trong Processing Layer

```mermaid
flowchart TD
    A[Dữ liệu thô] --> B[Kiểm tra dữ liệu thiếu]
    B --> C[Làm sạch dữ liệu]
    C --> D[Chuẩn hóa dữ liệu]
    D --> E[Tạo đặc trưng kỹ thuật]
    E --> F[Chia Train/Test]
    F --> G[Dữ liệu sẵn sàng huấn luyện]
```

### Công nghệ

- pandas
- NumPy
- scikit-learn

---

## 6. AI Model Layer

### Vai trò

AI Model Layer chịu trách nhiệm xây dựng, huấn luyện và dự đoán giá cổ phiếu bằng nhiều mô hình AI khác nhau.

### Các mô hình sử dụng

#### Linear Regression

- Mô hình hồi quy tuyến tính.
- Được sử dụng làm mô hình cơ sở để so sánh.

#### Random Forest

- Mô hình gồm nhiều cây quyết định.
- Có khả năng học các quan hệ phi tuyến.
- Giúp giảm hiện tượng overfitting.

#### LSTM

- Long Short-Term Memory.
- Là mạng nơ-ron phù hợp với dữ liệu chuỗi thời gian.
- Có khả năng ghi nhớ thông tin quá khứ để dự đoán giá trong tương lai.

### Kiến trúc tầng mô hình

```mermaid
flowchart TD
    A[Dữ liệu sau tiền xử lý] --> B{Chọn mô hình}
    B --> C[Linear Regression]
    B --> D[Random Forest]
    B --> E[LSTM]
    C --> F[Kết quả dự đoán]
    D --> F
    E --> F
```

---

## 7. Kiến trúc LSTM dự kiến

```mermaid
flowchart TD
    A[Input Sequence] --> B[LSTM Layer]
    B --> C[Dropout Layer]
    C --> D[Dense Layer 25 neurons]
    D --> E[Dense Layer 1 neuron]
    E --> F[Predicted Close Price]
```

### Công nghệ

- scikit-learn
- TensorFlow
- Keras

---

## 8. Evaluation Layer

### Vai trò

Evaluation Layer đánh giá và so sánh hiệu quả của các mô hình dự đoán.

### Chỉ số đánh giá

- MAE: Sai số tuyệt đối trung bình.
- MSE: Sai số bình phương trung bình.
- RMSE: Căn bậc hai của MSE.
- R² Score: Mức độ mô hình giải thích được dữ liệu.
- MAPE: Sai số trung bình theo phần trăm.

### Luồng đánh giá mô hình

```mermaid
flowchart TD
    A[Giá trị thực tế] --> C[Evaluation Layer]
    B[Giá trị dự đoán] --> C
    C --> D[MAE]
    C --> E[MSE]
    C --> F[RMSE]
    C --> G[R2 Score]
    C --> H[MAPE]
    D --> I[Bảng so sánh mô hình]
    E --> I
    F --> I
    G --> I
    H --> I
```

---

## 9. Signal Generation Layer

### Vai trò

Signal Generation Layer sinh tín hiệu giao dịch để hỗ trợ quyết định đầu tư.

### Chức năng

- Sinh tín hiệu BUY (mua).
- Sinh tín hiệu SELL (bán).
- Sinh tín hiệu HOLD (giữ).

### Cách tính tín hiệu

```
BUY:  Giá dự đoán > Giá hiện tại + ngưỡng tăng và xu hướng tăng
SELL: Giá dự đoán < Giá hiện tại - ngưỡng giảm và xu hướng giảm
HOLD: Khác BUY và SELL
```

### Công nghệ

- Python
- NumPy

---

## 10. UI Layer

### Vai trò

UI Layer cung cấp giao diện trực quan để người dùng thao tác với hệ thống.

### Chức năng

**Chức năng dự đoán chính:**
- Chọn mã cổ phiếu.
- Dự đoán giá đóng cửa ngày tiếp theo.
- Dự đoán giá đóng cửa 5 ngày tiếp theo.
- Dự đoán xu hướng (Tăng/Giảm).
- Dự đoán phần trăm biến động.

**Chức năng phân tích:**
- So sánh kết quả: Linear Regression, Random Forest, LSTM.
- Chọn mô hình tốt nhất dựa trên các chỉ số đánh giá.

**Chức năng hỗ trợ quyết định:**
- Sinh tín hiệu BUY / SELL / HOLD.
- Hiển thị gợi ý giao dịch.

**Hiển thị:**
- Biểu đồ giá thực tế.
- Biểu đồ giá dự đoán.
- Biểu đồ xu hướng.
- Bảng so sánh chỉ số: MAE, MSE, RMSE, R², MAPE.
- Tín hiệu giao dịch (BUY/SELL/HOLD).

### Công nghệ

- Streamlit
- Plotly
- Matplotlib

### Luồng tương tác người dùng

```mermaid
flowchart TD
    A[Người dùng] --> B[Chọn mã cổ phiếu]
    B --> C[Nhấn nút dự đoán]
    C --> D[Hệ thống xử lý dữ liệu]
    D --> E[Huấn luyện 3 mô hình]
    E --> F[So sánh kết quả]
    F --> G[Chọn mô hình tốt nhất]
    G --> H[Sinh tín hiệu giao dịch]
    H --> I[Trả về kết quả]
    I --> J[Hiển thị biểu đồ]
    I --> K[Hiển thị bảng đánh giá]
    I --> L[Hiển thị tín hiệu BUY/SELL/HOLD]
```

---

## 11. Cấu trúc thư mục dự kiến

```text
stock-price-prediction/
│
├── app.py
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── FPT/
│   │   ├── FPT_VN_linear_regression.pkl
│   │   ├── FPT_VN_random_forest.pkl
│   │   ├── FPT_VN_lstm_model.h5
│   │   └── FPT_VN_lstm_metadata.pkl
│   └── VCB/
│       └── ...
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate.py
│   ├── predict.py
│   └── signal_generator.py
│
└── reports/
    ├── FPT/
    │   ├── charts/
    │   └── metrics/
    └── VCB/
        ├── charts/
        └── metrics/
```

---

## 12. Bảng công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ | Python |
| Xử lý dữ liệu | Pandas, NumPy |
| Machine Learning | Scikit-Learn |
| Deep Learning | TensorFlow, Keras |
| Visualization | Matplotlib, Plotly |
| Giao diện | Streamlit |
| Nguồn dữ liệu | Yahoo Finance, yfinance |

---

## 13. Luồng dự đoán toàn bộ hệ thống

```mermaid
flowchart TD
    A[Người dùng] --> B[Chọn mã cổ phiếu]
    B --> C[Chọn khoảng thời gian]
    C --> D[Nhấn nút huấn luyện hoặc dự đoán]
    D --> E[Hệ thống xử lý dữ liệu]
    E --> F[Huấn luyện mô hình]
    F --> G[Đánh giá và so sánh mô hình]
    G --> H[Chọn mô hình tốt nhất]
    H --> I[Dự đoán giá cổ phiếu]
    I --> J[Sinh tín hiệu BUY/SELL/HOLD]
    J --> K[Hiển thị biểu đồ]
    J --> L[Hiển thị bảng đánh giá]
    J --> M[Hiển thị tín hiệu]
```

---

## 14. Hướng mở rộng hạ tầng

- Hỗ trợ thêm nhiều mã cổ phiếu.
- Cập nhật dữ liệu tự động.
- Tự động retrain mô hình.
- Lưu lịch sử dự đoán.
- Triển khai hệ thống lên Cloud.
- Tích hợp thêm chỉ báo kỹ thuật (Bollinger Bands, Stochastic, vv).
- Hỗ trợ cảnh báo tự động qua Email/SMS.
- Backtesting chiến lược giao dịch.
