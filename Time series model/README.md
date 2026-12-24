# Time series model

時間序列模型與分析練習。

## SARIMA 與 LSTM 模型之預測績效比較
以臺灣製造業生產指數為例。

### 資料與方法
- [政府資料開放平臺](https://data.gov.tw/dataset/16367)：季節調整後製造業生產指數（2021=100），1982/01–2026/11，共539筆月資料。
- 訓練期間515筆（LSTM 保留最後24筆驗證），測試期間24筆。
- Naive、SARIMA(0,1,4)(0,0,1)[12] with drift、LSTM（24期視窗、32 units、Early Stopping）。
- 比較固定起點24步預測與滾動單步預測；滾動預測更新觀測值而不重新估計模型參數。

### 研究結果
| Model | Method | MAE | RMSE | MAPE (%) | MASE |
|---|---|---:|---:|---:|---:|
| Naive | Fixed | 25.11 | 29.48 | 18.76 | 6.56 |
| SARIMA | Fixed | 20.88 | 24.57 | 15.59 | 5.45 |
| LSTM | Fixed | 24.09 | 28.21 | 18.01 | 6.29 |
| Naive | Rolling | 3.47 | 4.54 | 2.73 | 0.90 |
| SARIMA | Rolling | 3.89 | 4.78 | 3.08 | 1.02 |
| LSTM | Rolling | 3.51 | 4.56 | 2.77 | 0.92 |

本測試期間，SARIMA 固定起點預測 RMSE 較 Naive 降低約16.65%；滾動單步則以 Naive 最佳。三種模型的固定起點預測均低估後期成長。結果限於單一測試期間，不能推論某模型普遍優越。MASE 使用訓練集12期季節性差分的平均絕對值作為分母。

### 執行方式
在本資料夾開啟終端機，先安裝 R 套件 forecast、tseries、TSA，以及 Python 套件 pandas、numpy、matplotlib、scikit-learn、tensorflow。建議 Python 3.12、TensorFlow 2.16.1、NumPy 1.26.4。

1. 執行 `Rscript SARIMA_Naive.R`，產生三份中間 CSV。
2. 執行 `python LSTM.py`，訓練模型並匯出最終比較結果。

- [SARIMA_Naive.R](SARIMA_Naive.R)
- [LSTM.py](LSTM.py)
- [MPI.csv](MPI.csv)

以上績效為原研究報告數值，環境差異可能造成重跑結果不同。
