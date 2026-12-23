# 基於遞迴神經網路的血糖預測與模型比較
Blood Glucose Forecasting Using RNN, LSTM and GRU

機器學習 Week 12 課堂作品｜張圳緯｜授課：吳周駿老師。以教師教材為基礎完成練習並整理比較圖表。

## 研究設計
教學模擬 CGM 14 天、4,032 筆，每 5 分鐘一筆。依時間切分 10/2/2 天；只用訓練集估計標準化參數。以過去 24 筆預測 30 分鐘後血糖。

![CGM](figures/cgm.png)

## 模型結果
| 模型 | RMSE (mg/dL) | MAE | 參數 |
|---|---:|---:|---:|
| Naive | 13.98 | 9.99 | 0 |
| SimpleRNN | 12.02 | 8.21 | 1121 |
| LSTM | 12.40 | 8.23 | 4385 |
| GRU | 11.40 | 7.72 | 3393 |
| 多變量 LSTM | 9.96 | — | 4641 |

多變量 LSTM 加入時刻的 sin/cos 特徵，RMSE 相對基準降低約 28.8%。

![Comparison](figures/comparison.png)
![Forecast](figures/forecast.png)

## 執行方式
在 Colab 開啟 RNN_Analysis.ipynb 並依序執行；使用 NumPy、Pandas、Matplotlib、TensorFlow/Keras。資料由程式生成，不需外部 CSV。原始訓練結果已保留，重新執行可能略有差異。

## 限制
模擬資料的餐時規律可能有利於時間特徵；不同視窗的測試目標時間略異。單次切割及測試集比較不足以證明泛化或臨床預警能力。

[完整圖文報告](RNN_Report.pdf)
