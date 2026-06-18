# Lenh CMD train, test va evaluate thu cong

File nay tong hop cac lenh chay truc tiep bang Windows CMD cho he thong du doan gia co phieu.

Chay tat ca lenh tai thu muc goc project:

```bat
cd "C:\30_myLearning\spkt\16_TRI TUE NHAN TAO\DO_AN\source-code\ttnt-stock-price-prediction"
```

## 1. Cai dependency

```bat
pip install -r requirements.txt
```

## 2. Thiet lap bien dung chung

```bat
set TICKER=FPT.VN
set LABEL=FPT
set START=2020-01-01
set END=2026-06-18
set MODEL=linear_regression
```

`MODEL` co the nhan mot trong cac gia tri:

```text
linear_regression
random_forest
lstm
```

Vi du doi sang HPG:

```bat
set TICKER=HPG.VN
set LABEL=HPG
```

## 3. Xem danh sach ma co phieu ho tro

```bat
python -c "from src.config import STOCK_GROUPS; [print(g + ': ' + ', '.join(t)) for g,t in STOCK_GROUPS.items()]"
```

## 4. Tai du lieu, lam sach va tao feature

Lenh nay tai du lieu tu Yahoo Finance, luu raw data, lam sach, tao feature ky thuat va luu processed data.

```bat
python -c "from src.data_loader import load_or_update_stock_data, save_processed_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=True); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=True); path=save_processed_data(t,data); print('Raw rows:',len(raw)); print('Train rows:',len(data)); print('Processed:',path)"
```

Neu muon dung lai file raw da co va chi tai them khi thieu khoang ngay:

```bat
python -c "from src.data_loader import load_or_update_stock_data, save_processed_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=True); path=save_processed_data(t,data); print('Raw rows:',len(raw)); print('Train rows:',len(data)); print('Processed:',path)"
```

## 5. Train 1 mo hinh va evaluate tren tap test

Pipeline se tu chia train/test theo thu tu thoi gian, khong shuffle.

```bat
python -c "from src.data_loader import load_or_update_stock_data, save_processed_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.train_model import train_model; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=True); save_processed_data(t,data); r=train_model(t,'%MODEL%',data,test_size=0.2,look_back_days=60,epochs=20,batch_size=32); print('Model:',r.display_name); print('Model path:',r.model_path); print('Chart path:',r.prediction_chart_path); print('Metrics:',r.metrics)"
```

Vi du train Linear Regression:

```bat
set MODEL=linear_regression
python -c "from src.data_loader import load_or_update_stock_data, save_processed_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.train_model import train_model; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=True); save_processed_data(t,data); r=train_model(t,'%MODEL%',data,test_size=0.2,look_back_days=60,epochs=20,batch_size=32); print('Model:',r.display_name); print('Model path:',r.model_path); print('Chart path:',r.prediction_chart_path); print('Metrics:',r.metrics)"
```

Vi du train Random Forest Regressor:

```bat
set MODEL=random_forest
python -c "from src.data_loader import load_or_update_stock_data, save_processed_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.train_model import train_model; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=True); save_processed_data(t,data); r=train_model(t,'%MODEL%',data,test_size=0.2,look_back_days=60,epochs=20,batch_size=32); print('Model:',r.display_name); print('Model path:',r.model_path); print('Chart path:',r.prediction_chart_path); print('Metrics:',r.metrics)"
```

Vi du train Long Short-Term Memory:

```bat
set MODEL=lstm
python -c "from src.data_loader import load_or_update_stock_data, save_processed_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.train_model import train_model; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=True); save_processed_data(t,data); r=train_model(t,'%MODEL%',data,test_size=0.2,look_back_days=60,epochs=20,batch_size=32); print('Model:',r.display_name); print('Model path:',r.model_path); print('Chart path:',r.prediction_chart_path); print('Metrics:',r.metrics)"
```

## 6. Train ca 3 mo hinh, evaluate, luu report va chon mo hinh tot nhat

Lenh nay tuong ung chuc nang so sanh tat ca mo hinh tren web.

```bat
python -c "from src.data_loader import load_or_update_stock_data, save_processed_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.train_model import train_multiple_models; from src.evaluate import build_evaluation_table, save_metrics_report, select_best_model; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=True); save_processed_data(t,data); results=train_multiple_models(t,data,test_size=0.2,look_back_days=60,epochs=20,batch_size=32); metrics={k:v.metrics for k,v in results.items()}; print(build_evaluation_table(metrics).to_string(index=False)); print('Best:',select_best_model(metrics)); print('Metrics report:',save_metrics_report(t,metrics)); [print(k, v.model_path, v.prediction_chart_path) for k,v in results.items()]"
```

Ket qua se sinh:

```text
models/<MA>/
reports/<MA>/metrics/
reports/<MA>/charts/
```

Vi du:

```text
models/FPT/FPT_VN_linear_regression.pkl
models/FPT/FPT_VN_random_forest.pkl
models/FPT/FPT_VN_lstm_model.h5
models/FPT/FPT_VN_lstm_metadata.pkl
reports/FPT/metrics/FPT_VN_metrics.csv
reports/FPT/charts/FPT_VN_linear_regression_prediction.png
```

## 7. Test load model da train

```bat
python -c "from src.predict import load_trained_model; a=load_trained_model('%TICKER%','%MODEL%'); print('Loaded:',a['model_path']); print('Model type:',a['model_type'])"
```

## 8. Du doan gia dong cua ngay giao dich ke tiep

```bat
python -c "from src.data_loader import load_or_update_stock_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.predict import predict_next_close; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); data=prepare_model_data(clean_stock_data(raw),drop_missing_target=False); r=predict_next_close(t,'%MODEL%',data); print('Model:',r.display_name); print('Target date:',r.target_date.date()); print('Predicted close:',r.predicted_close); print('Model path:',r.model_path)"
```

## 9. Du doan 5 ngay giao dich toi

```bat
python -c "from src.data_loader import load_or_update_stock_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.predict import forecast_future_closes; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); data=prepare_model_data(clean_stock_data(raw),drop_missing_target=False); f=forecast_future_closes(t,'%MODEL%',data,horizon_days=5); print(f.to_string(index=False))"
```

Co the doi `horizon_days=5` thanh so ngay khac, vi du 10:

```bat
python -c "from src.data_loader import load_or_update_stock_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.predict import forecast_future_closes; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); data=prepare_model_data(clean_stock_data(raw),drop_missing_target=False); f=forecast_future_closes(t,'%MODEL%',data,horizon_days=10); print(f.to_string(index=False))"
```

## 10. Sinh tin hieu BUY, SELL, HOLD

Lenh nay dung gia hien tai la gia dong cua moi nhat trong du lieu va nguong mac dinh `2%`.

```bat
python -c "from src.data_loader import load_or_update_stock_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.predict import forecast_future_closes; from src.signal_generator import generate_signals_from_forecast; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=False); f=forecast_future_closes(t,'%MODEL%',data,horizon_days=5); s=generate_signals_from_forecast(f,current_price=float(clean['Close'].iloc[-1]),threshold_percent=2.0); print(s.to_string(index=False))"
```

Neu muon doi nguong tin hieu sang `1.5%`:

```bat
python -c "from src.data_loader import load_or_update_stock_data; from src.preprocessing import clean_stock_data; from src.feature_engineering import prepare_model_data; from src.predict import forecast_future_closes; from src.signal_generator import generate_signals_from_forecast; t='%TICKER%'; raw=load_or_update_stock_data(t,'%START%','%END%',force_refresh=False); clean=clean_stock_data(raw); data=prepare_model_data(clean,drop_missing_target=False); f=forecast_future_closes(t,'%MODEL%',data,horizon_days=5); s=generate_signals_from_forecast(f,current_price=float(clean['Close'].iloc[-1]),threshold_percent=1.5); print(s.to_string(index=False))"
```

## 11. Xem file model va report sau khi train

```bat
dir models\%LABEL%
dir reports\%LABEL%\metrics
dir reports\%LABEL%\charts
```

## 12. Xem noi dung file metric CSV

```bat
type reports\%LABEL%\metrics\%LABEL%_VN_metrics.csv
```

## 13. Chay Streamlit UI de doi chieu ket qua

```bat
streamlit run app.py
```

## 14. Quy trinh CMD khuyen dung

1. Cai dependency.
2. Set `TICKER`, `LABEL`, `START`, `END`.
3. Chay lenh tai va xu ly du lieu.
4. Chay train ca 3 mo hinh.
5. Xem bang metric va model tot nhat.
6. Chay du doan 5 ngay toi.
7. Sinh tin hieu BUY, SELL, HOLD.
8. Mo Streamlit neu can xem bieu do tuong tac.

## 15. Ghi chu quan trong

- Du lieu co phieu la chuoi thoi gian, pipeline hien tai chia train/test theo thu tu thoi gian va khong shuffle.
- Metric sau train la metric tren tap test.
- Long Short-Term Memory co the train lau hon Linear Regression va Random Forest Regressor.
- Tin hieu BUY, SELL, HOLD chi mang tinh tham khao trong pham vi do an, khong phai khuyen nghi dau tu.
