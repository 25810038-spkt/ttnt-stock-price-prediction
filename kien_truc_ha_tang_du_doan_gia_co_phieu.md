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
    E --> F[UI Layer]
    F --> G[Người dùng]
```

---

## 3. Luồng xử lý dữ liệu

```mermaid
flowchart TD
    A[Thu thập dữ liệu cổ phiếu] --> B[Lưu dữ liệu thô]
    B --> C[Làm sạch dữ liệu]
    C --> D[Chuẩn hóa dữ liệu]
    D --> E[Feature Engineering]
    E --> F[Chia Train/Test]
    F --> G[Huấn luyện mô hình]
    G --> H[Đánh giá mô hình]
    H --> I[Dự đoán giá cổ phiếu]
    I --> J[Hiển thị biểu đồ và kết quả]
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

## 9. UI Layer

### Vai trò

UI Layer cung cấp giao diện trực quan để người dùng thao tác với hệ thống.

### Chức năng

- Chọn mã cổ phiếu.
- Chọn mô hình dự đoán.
- Chọn khoảng thời gian dữ liệu.
- Hiển thị biểu đồ giá thực tế.
- Hiển thị giá dự đoán.
- Hiển thị bảng so sánh chỉ số đánh giá mô hình.

### Công nghệ

- Streamlit
- Plotly
- Matplotlib

### Luồng tương tác người dùng

```mermaid
flowchart TD
    A[Người dùng] --> B[Chọn mã cổ phiếu]
    B --> C[Chọn mô hình dự đoán]
    C --> D[Nhấn nút dự đoán]
    D --> E[Hệ thống xử lý dữ liệu]
    E --> F[Trả về kết quả dự đoán]
    F --> G[Hiển thị biểu đồ]
    F --> H[Hiển thị bảng đánh giá]
```

---

## 10. Cấu trúc thư mục dự kiến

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
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   └── lstm_model.h5
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
│
└── reports/
    └── charts/
```

---

## 11. Bảng công nghệ sử dụng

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

## 12. Hướng mở rộng hạ tầng

- Hỗ trợ thêm nhiều mã cổ phiếu.
- Cập nhật dữ liệu tự động.
- Tự động retrain mô hình.
- Lưu lịch sử dự đoán.
- Triển khai hệ thống lên Cloud.
- Bổ sung cảnh báo xu hướng tăng hoặc giảm giá.
