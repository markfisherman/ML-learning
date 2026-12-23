# 基於遞迴神經網路的血糖預測與模型比較

Blood Glucose Forecasting Using RNN, LSTM and GRU

機器學習第十二週課堂作品，授課教師：吳周駿。使用教學模擬 CGM 資料（非真實患者資料），共 4032 筆，每五分鐘一筆。依時間切分訓練、驗證與測試集，僅使用訓練集統計量標準化。

## 模型比較

| 模型 | 30 分鐘預測 RMSE (mg/dL) |
|---|---:|
| Naive | 13.98 |
| SimpleRNN | 12.02 |
| LSTM | 12.40 |
| GRU | 11.40 |
| 多變量 LSTM | 9.96 |

多變量 LSTM 加入週期性時間特徵後，RMSE 相較基準下降約 28.8%。

## 延伸分析
- LSTM 回看 1、2、3 小時的 RMSE 分別為 11.24、12.40、13.69。
- 60 分鐘預測：Naive 22.78、LSTM 19.90。
- NumPy 實作 RNN 前向傳播，與 Keras 結果核對。

## 研究限制
結果來自單一模擬資料與實驗設定，不代表真實臨床預警能力。課堂教材與練習成果整理，非自行開發原始教材。

工具：Python、TensorFlow、Keras、NumPy、Pandas、Matplotlib。
