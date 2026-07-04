# Hệ thống dự đoán giá cổ phiếu

Dự án triển khai hệ thống dự đoán giá cổ phiếu theo tài liệu `kien_truc_ha_tang_du_doan_gia_co_phieu.md`. Hệ thống dùng dữ liệu lịch sử từ Yahoo Finance thông qua `yfinance`, hỗ trợ nhiều nhóm cổ phiếu Việt Nam, và cung cấp giao diện Streamlit để train, đánh giá, so sánh, dự đoán và sinh tín hiệu giao dịch.

## Cài đặt

Yêu cầu Python 3.11+.

```bat
py -3.11 -m venv .venv
```

Activate `.venv`:

```powershell
.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

CMD:

```bat
.venv\Scripts\activate.bat
```

Git Bash:

```bash
source .venv/Scripts/activate
```

Cài thư viện:

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Deactivate `.venv`:

```bat
deactivate
```

## Chạy ứng dụng

Sau khi đã activate `.venv`:

```bat
streamlit run app.py
```

Hoặc chạy trực tiếp không cần activate:

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

Sau khi chạy, mở địa chỉ Streamlit hiển thị trong terminal, thường là `http://localhost:8501`.

## Cổ phiếu hỗ trợ

- Công nghệ: `FPT.VN`, `CMG.VN`, `VGI.VN`
- Ngân hàng: `VCB.VN`, `TCB.VN`, `MBB.VN`, `ACB.VN`, `CTG.VN`, `BID.VN`, `VPB.VN`
- Thép - Công nghiệp: `HPG.VN`, `HSG.VN`, `NKG.VN`
- Bán lẻ - Tiêu dùng: `MWG.VN`, `FRT.VN`, `PNJ.VN`, `VNM.VN`
- Bất động sản - Khu công nghiệp: `KBC.VN`, `IDC.VN`, `KDH.VN`, `NLG.VN`, `VHM.VN`, `VIC.VN`
- Năng lượng - Dầu khí: `PVD.VN`, `PVT.VN`, `POW.VN`, `GAS.VN`
- Logistics - Cảng biển: `GMD.VN`, `HAH.VN`, `VSC.VN`
- Hóa chất - Phân bón: `DCM.VN`, `DPM.VN`, `DGC.VN`
- Tài nguyên - Khoáng sản: `MSR.VN`

## Kiến trúc

Dự án được chia theo các layer trong tài liệu thiết kế:

```text
app.py                         # UI Layer - Streamlit
data/raw/                      # CSV dữ liệu raw tải từ Yahoo Finance
data/processed/                # CSV dữ liệu đã feature engineering
models/<MÃ>/                   # Model và metadata/scaler đã train theo từng mã, ví dụ models/FPT
reports/<MÃ>/charts/           # Biểu đồ dự đoán theo từng mã, ví dụ reports/FPT/charts
reports/<MÃ>/metrics/          # Bảng metric theo từng mã, ví dụ reports/FPT/metrics
reports/<MÃ>/history/          # Lịch sử dự đoán và bảng so sánh với giá thực tế
src/config.py                  # Cấu hình đường dẫn, ticker, model type
src/data_loader.py             # Data Layer
src/preprocessing.py           # Processing Layer - cleaning/split/scale
src/feature_engineering.py     # Processing Layer - feature xu hướng, động lượng, biến động, thanh khoản
src/train_model.py             # AI Model Layer - train và lưu model
src/predict.py                 # AI Model Layer - load model, dự đoán 1 ngày và nhiều ngày
src/evaluate.py                # Evaluation Layer - metric, so sánh và chọn best model
src/risk_analysis.py           # Risk Analysis Layer - trạng thái, giá điều chỉnh, bất thường
src/signal_generator.py        # Signal Generation Layer - BUY/SELL/HOLD
src/prediction_history.py      # Prediction History Layer - lưu và đối chiếu dự đoán
```

`app.py` chỉ điều phối UI và gọi các module trong `src`, không dồn toàn bộ logic vào một file.

## Luồng dữ liệu

1. Người dùng chọn mã cổ phiếu, khoảng thời gian, mô hình và ngưỡng tín hiệu trên Streamlit.
2. `src/data_loader.py` tải dữ liệu từ Yahoo Finance bằng `yfinance`.
3. Dữ liệu raw được lưu tại `data/raw/{TICKER}.csv`.
4. `src/preprocessing.py` làm sạch dữ liệu, chuẩn hóa kiểu ngày, xử lý thiếu và loại dòng lỗi.
5. `src/feature_engineering.py` tạo bộ feature kỹ thuật gồm giá gốc, MA, EMA, RSI, MACD, biến động giá và biến động volume.
6. Target là giá `Close` của ngày giao dịch kế tiếp.
7. Dữ liệu được chia Train/Validation/Test theo thứ tự thời gian, không shuffle.
8. Scaler chỉ fit trên Train Set, sau đó transform Validation/Test để tránh rò rỉ dữ liệu.
9. `src/train_model.py` train Linear Regression, Random Forest và LSTM; Validation dùng để chọn/tinh chỉnh cấu hình khi phù hợp.
10. `src/evaluate.py` tính MAE, MSE, RMSE, R2 Score, MAPE cho Train/Validation/Test và chọn mô hình tốt nhất theo RMSE trên Test.
11. `src/risk_analysis.py` kiểm tra ảnh hưởng `Adj Close`, trạng thái giao dịch suy luận và bất thường giá/volume.
12. `src/predict.py` dự đoán giá đóng cửa ngày tới và forecast nhiều ngày tới.
13. `src/signal_generator.py` sinh tín hiệu `BUY`, `SELL`, `HOLD` từ giá dự đoán, xu hướng, ngưỡng biến động và cảnh báo rủi ro.
14. `src/prediction_history.py` lưu lịch sử dự đoán và so sánh lại với giá thực tế khi có dữ liệu mới.
15. Streamlit hiển thị giá thực tế, giá dự đoán, cảnh báo rủi ro, lịch sử dự đoán, bảng Train/Validation/Test metrics, best model và tín hiệu giao dịch.

## Chức năng chính

- Dự đoán giá đóng cửa ngày giao dịch kế tiếp.
- Dự đoán giá đóng cửa 5 ngày giao dịch tới, có thể chỉnh 1-10 ngày trong UI.
- Dự đoán xu hướng `UP`, `DOWN`, `SIDEWAYS`.
- Dự đoán phần trăm biến động so với giá hiện tại.
- So sánh Linear Regression, Random Forest Regressor và LSTM.
- Chọn mô hình tốt nhất dựa trên RMSE.
- Sinh tín hiệu `BUY`, `SELL`, `HOLD`.
- Hiển thị bảng và biểu đồ MAE, MSE, RMSE, R2 Score, MAPE.
- Hiển thị Train/Validation/Test metrics.
- Cảnh báo trạng thái cổ phiếu, giá điều chỉnh, tăng trần/giảm sàn liên tiếp, biến động giá và volume bất thường.
- Lưu lịch sử dự đoán và so sánh dự đoán với giá thực tế sau khi dữ liệu mới xuất hiện.

## Feature Engineering

Bộ feature đầu vào cuối cùng gồm:

| Feature | Vai trò |
|---|---|
| `Open` | Giá mở cửa, phản ánh điểm bắt đầu phiên giao dịch. |
| `High` | Giá cao nhất trong phiên, hỗ trợ mô hình học biên độ tăng. |
| `Low` | Giá thấp nhất trong phiên, hỗ trợ mô hình học biên độ giảm. |
| `Close` | Giá đóng cửa hiện tại, nền tảng để dự đoán `Close(t+1)`. |
| `Volume` | Khối lượng giao dịch, đại diện cho thanh khoản. |
| `MA_5` | Trung bình động 5 phiên, bắt xu hướng rất ngắn hạn. |
| `MA_10` | Trung bình động 10 phiên, bắt xu hướng ngắn hạn. |
| `MA_20` | Trung bình động 20 phiên, bắt xu hướng trung hạn. |
| `MA_30` | Trung bình động 30 phiên, bổ sung góc nhìn trung hạn dài hơn. |
| `MA_50` | Trung bình động 50 phiên, giúp mô hình quan sát xu hướng nền. |
| `EMA_12` | Trung bình động hàm mũ 12 phiên, nhạy hơn với giá mới. |
| `EMA_26` | Trung bình động hàm mũ 26 phiên, thể hiện xu hướng chậm hơn. |
| `RSI_14` | Đo động lượng tăng/giảm trong 14 phiên. |
| `MACD` | Chênh lệch EMA 12 và EMA 26, phản ánh động lượng xu hướng. |
| `MACD_Signal` | Đường tín hiệu của MACD. |
| `MACD_Hist` | Chênh lệch MACD và MACD Signal. |
| `Daily_Return` | Tỷ suất sinh lời theo ngày của giá đóng cửa. |
| `Volatility_10` | Độ biến động 10 phiên, tính bằng rolling standard deviation của `Daily_Return`. |
| `High_Low_Spread` | Biên độ dao động trong ngày: `(High - Low) / Close`. |
| `Open_Close_Return` | Tỷ lệ thay đổi trong phiên: `(Close - Open) / Open`. |
| `Volume_Change` | Tỷ lệ thay đổi volume so với phiên trước. |

Các feature này giúp mô hình học xu hướng, động lượng, biến động giá và thanh khoản. `Date`, `Target` và `TargetDate` không được đưa vào input model. `Target` vẫn là `Close(t+1)`, còn `TargetDate` chỉ dùng để hiển thị. Trong UI có thể bật chế độ dùng giá đã điều chỉnh; khi đó OHLC được điều chỉnh theo tỷ lệ `Adj Close / Close` trước khi tạo feature và target.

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

## Tín hiệu giao dịch

Signal Generation Layer dùng quy tắc:

```text
BUY  = giá dự đoán tăng vượt ngưỡng và xu hướng UP
SELL = giá dự đoán giảm vượt ngưỡng và xu hướng DOWN
HOLD = các trường hợp còn lại
```

Ngưỡng mặc định là `2%` và có thể chỉnh trong UI.

## Chỉ số đánh giá

- `MAE`: sai số tuyệt đối trung bình.
- `MSE`: sai số bình phương trung bình.
- `RMSE`: căn bậc hai của MSE, cùng đơn vị với giá.
- `R2 Score`: mức độ mô hình giải thích được biến động dữ liệu.
- `MAPE`: sai số phần trăm tuyệt đối trung bình.

Các mô hình được so sánh trên cùng tập test theo thời gian để tránh rò rỉ dữ liệu tương lai.

## Validation Set

Pipeline hiện chia dữ liệu theo thời gian thành:

```text
Train Set -> Validation Set -> Test Set
```

Không shuffle dữ liệu. Scaler chỉ học trên Train Set, sau đó transform Validation/Test. Validation Set dùng để theo dõi/tinh chỉnh mô hình, còn Test Set chỉ dùng để đánh giá cuối cùng.

## Cảnh báo rủi ro

`src/risk_analysis.py` kiểm tra:

- Chênh lệch giữa `Close` và `Adj Close` nếu Yahoo Finance cung cấp, nhằm cảnh báo ảnh hưởng của cổ tức, chia tách hoặc thưởng cổ phiếu.
- Trạng thái giao dịch chính thức/nhập tay từ `data/reference/stock_status.csv` nếu có nguồn dữ liệu được cấu hình.
- Trạng thái giao dịch suy luận từ dữ liệu có sẵn. Yahoo Finance không cung cấp trạng thái chính thức như cảnh báo, kiểm soát, hạn chế giao dịch, đình chỉ hoặc hủy niêm yết.
- Tăng trần liên tiếp, giảm sàn liên tiếp, biến động giá bất thường.
- Volume tăng/giảm đột biến so với trung bình 20 phiên.

Nếu có cảnh báo rủi ro, hệ thống vẫn dự đoán nhưng UI sẽ hiển thị cảnh báo rõ ràng và Signal Generation Layer sẽ kết hợp rủi ro khi sinh `BUY/SELL/HOLD`.

## Lịch sử dự đoán

Mỗi lần train hoặc predict thành công, hệ thống lưu lịch sử tại:

```text
reports/<MÃ>/history/
```

Các trường chính gồm ticker, ngày dự đoán, giá hiện tại, giá dự đoán, target date, xu hướng, % biến động, tín hiệu và mô hình sử dụng. Khi có dữ liệu mới, hệ thống đối chiếu target date với giá `Close` thực tế để tính sai số và tổng hợp lại MAE, MSE, RMSE, R2 Score, MAPE theo từng mô hình.

## Cập nhật dữ liệu

Trong giao diện Streamlit, bật tùy chọn `Cập nhật lại dữ liệu từ Yahoo Finance` trước khi train hoặc predict để tải lại dữ liệu mới. Nếu không bật, hệ thống sẽ dùng file raw đã lưu khi khoảng ngày yêu cầu đã có đủ dữ liệu.

## Giả định triển khai

- Target dự đoán là `Close` của ngày giao dịch kế tiếp để tránh mô hình học trực tiếp `Close` cùng ngày.
- MA dùng cửa sổ `5`, `10`, `20`, `30`, `50`.
- RSI dùng 14 ngày, MACD dùng cấu hình 12/26/9.
- Train/Validation/Test mặc định là 70/10/20 theo thứ tự thời gian.
- LSTM look-back mặc định là 60 ngày và có thể chỉnh trong UI.
- Ngày dự đoán kế tiếp được ước lượng bằng ngày làm việc kế tiếp (`pandas.tseries.offsets.BDay`), chưa xử lý riêng lịch nghỉ lễ Việt Nam.
- Forecast 5 ngày dùng cách dự đoán lặp. Vì tương lai chưa có Open/High/Low/Volume thật, hệ thống tạo OHLCV ước lượng từ giá dự đoán và volume trung bình gần nhất để tính tiếp các feature như MA, EMA, RSI, MACD, volatility, spread và volume change.
- Model được lưu theo từng mã cổ phiếu, ví dụ `models/FPT/FPT_VN_linear_regression.pkl`, để tránh ghi đè khi train nhiều ticker.
- Report được lưu theo từng mã cổ phiếu, ví dụ `reports/FPT/charts/` và `reports/FPT/metrics/`, để dễ tra cứu khi train nhiều model.
- Yahoo Finance không cung cấp trạng thái chính thức như cảnh báo/kiểm soát/hạn chế/đình chỉ/hủy niêm yết. Nếu có nguồn chính thức, có thể nhập vào `data/reference/stock_status.csv`; nếu không, hệ thống chỉ cảnh báo suy luận từ dữ liệu giá và volume.
- Tín hiệu BUY/SELL/HOLD chỉ là tín hiệu hỗ trợ quyết định trong đồ án, không phải khuyến nghị đầu tư thực tế.

## Gợi ý cải thiện

- Thêm lịch giao dịch và ngày nghỉ lễ của HOSE/HNX/UPCOM.
- Bổ sung chỉ báo kỹ thuật như Bollinger Bands, Stochastic, ATR, OBV.
- Bổ sung backtesting rolling window và backtesting chiến lược tín hiệu.
- Cảnh báo tự động qua Email/SMS/Telegram.
- Lưu lịch sử dự đoán vào database.
- Tự động retrain theo lịch.
- Thêm model như XGBoost, GRU, Transformer.
- Bổ sung unit test và pipeline CI.
- Deploy lên cloud hoặc nội bộ khoa/trường.
