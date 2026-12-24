# -*- coding: utf-8 -*-
"""
Created on Thu Dec 24 15:48:52 2026

@author: User
"""

# ==========================================
# 1. 套件載入與資料匯入
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 匯入 LSTM 建模資料
data = pd.read_csv(r"LSTM_Data.csv")

# 匯入 Naive 與 SARIMA 預測結果
forecast_results = pd.read_csv(r"Forecast_Results.csv")

# 匯入模型績效比較表
performance_table = pd.read_csv(r"Model_Performance.csv")

# 將日期欄位轉換為日期格式
data["Date"] = pd.to_datetime(data["Date"])
forecast_results["Date"] = pd.to_datetime(forecast_results["Date"])

# 查看前五筆資料
print(data.head())

# 查看資料維度
print(data.shape)

# 確認訓練集與測試集筆數
print(data["Set"].value_counts())

# 查看原有模型績效
print(performance_table)

# ==========================================
# 2. Log 轉換與一階差分
# ==========================================

# 依照日期排序
data = data.sort_values("Date").reset_index(drop=True)

# 進行 Log 轉換
data["Log_MPI"] = np.log(data["MPI"])

# 進行一階差分
data["Diff_MPI"] = data["Log_MPI"].diff()

# 移除差分產生的第一筆缺失值
data = data.dropna(subset=["Diff_MPI"]).reset_index(drop=True)

# 切分訓練集與測試集
train = data[data["Set"] == "Train"].copy()
test = data[data["Set"] == "Test"].copy()

# 查看轉換後的資料
print(data.head())

# 確認資料筆數
print("訓練集筆數：", len(train))
print("測試集筆數：", len(test))

# 繪製訓練集轉換前後的時間序列圖
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

# 原始時間序列
axes[0].plot(train["Date"], train["MPI"])
axes[0].set_title("Original MPI")

# Log 轉換後的時間序列
axes[1].plot(train["Date"], train["Log_MPI"])
axes[1].set_title("Log Transformed MPI")

# Log 轉換與一階差分後的時間序列
axes[2].plot(train["Date"], train["Diff_MPI"])
axes[2].set_title("First Differenced Log MPI")
axes[2].axhline(0, color="red", linestyle="--")

plt.tight_layout()
plt.show()

# ==========================================
# 3. 資料切分與標準化
# ==========================================

from sklearn.preprocessing import StandardScaler

# 設定驗證集筆數
val_size = 24

# 依照時間順序切分訓練集與驗證集
train_fit = train.iloc[:-val_size].copy()
val = train.iloc[-val_size:].copy()

# 建立標準化工具
scaler = StandardScaler()

# 使用訓練集估計標準化參數並進行轉換
train_scaled = scaler.fit_transform(
    train_fit[["Diff_MPI"]]
)

# 使用相同參數轉換驗證集
val_scaled = scaler.transform(
    val[["Diff_MPI"]]
)

# 使用相同參數轉換測試集
test_scaled = scaler.transform(
    test[["Diff_MPI"]]
)

# 確認各資料集筆數
print("訓練集筆數：", len(train_scaled))
print("驗證集筆數：", len(val_scaled))
print("測試集筆數：", len(test_scaled))

# 查看標準化參數
print("原始訓練集平均數：", scaler.mean_[0])
print("原始訓練集標準差：", scaler.scale_[0])

# 確認標準化結果
print("標準化後平均數：", np.mean(train_scaled))
print("標準化後標準差：", np.std(train_scaled))

# 繪製標準化後的訓練集
plt.figure(figsize=(12, 4))
plt.plot(train_fit["Date"], train_scaled)
plt.axhline(0, color="red", linestyle="--")
plt.title("Standardized Training Data")
plt.xlabel("Year")
plt.ylabel("Standardized Value")
plt.tight_layout()
plt.show()

# ==========================================
# 4. 建立滑動視窗（Sliding Window）
# ==========================================

# 設定回顧期數為24個月
lookback = 24

# 建立滑動視窗函數
def create_sequences(dataset, lookback):
    X = []
    y = []

    for i in range(lookback, len(dataset)):
        X.append(dataset[i-lookback:i])
        y.append(dataset[i, 0])

    return np.array(X), np.array(y)

# 建立訓練集滑動視窗
X_train, y_train = create_sequences(train_scaled, lookback)

# 將訓練集最後24期接到驗證集前面
# 讓驗證集第一期也具有完整的歷史資料
val_input = np.concatenate((train_scaled[-lookback:], val_scaled), axis=0)

# 建立驗證集滑動視窗
X_val, y_val = create_sequences(val_input, lookback)

# 查看訓練集資料維度
print("X_train shape：", X_train.shape)
print("y_train shape：", y_train.shape)

# 查看驗證集資料維度
print("X_val shape：", X_val.shape)
print("y_val shape：", y_val.shape)

# ==========================================
# 5. LSTM 模型建立
# ==========================================

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.optimizers import Adam

# 設定隨機種子，提高結果的可重現性
tf.keras.utils.set_random_seed(42)

# 建立 Sequential 模型
model = Sequential()

# 建立輸入層
model.add(Input(shape=(lookback, 1)))

# 建立 LSTM 層，設定32個 units
model.add(LSTM(32))

# 建立輸出層，預測下一期的數值
model.add(Dense(1))

# 設定最佳化演算法與損失函數
model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")

# 顯示模型架構
model.summary()

# ==========================================
# 6. LSTM 模型訓練
# ==========================================

from tensorflow.keras.callbacks import EarlyStopping

# 建立 Early Stopping 機制
early_stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)

# 開始訓練 LSTM 模型
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=150, batch_size=32, callbacks=[early_stop], shuffle=False, verbose=1)

# 取得訓練集與驗證集的 Loss
train_loss = history.history["loss"]
val_loss = history.history["val_loss"]

# 找出驗證集 Loss 最低的 Epoch
best_epoch = np.argmin(val_loss) + 1

# 顯示模型訓練結果
print("實際訓練 Epoch 數：", len(train_loss))
print("最佳 Epoch：", best_epoch)
print("最佳 Training Loss：", train_loss[best_epoch - 1])
print("最佳 Validation Loss：", min(val_loss))

# ==========================================
# 繪製模型訓練過程
# ==========================================

plt.figure(figsize=(10, 5))

# 繪製訓練集 Loss
plt.plot(range(1, len(train_loss) + 1), train_loss, label="Training Loss")

# 繪製驗證集 Loss
plt.plot(range(1, len(val_loss) + 1), val_loss, label="Validation Loss")

# 標示最佳 Epoch
plt.axvline(best_epoch, color="red", linestyle="--", label="Best Epoch")

# 設定圖形標題與座標軸
plt.title("LSTM Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 7. LSTM 固定起點多步預測
# ==========================================

# 設定預測期數
h = len(test)

# 合併訓練集與驗證集的歷史觀測值
history_scaled = np.concatenate((train_scaled, val_scaled), axis=0)

# 取得預測起點之前的最後24期資料
window = history_scaled[-lookback:].copy()

# 建立儲存預測值的容器
fixed_predictions = []

# 進行24期遞迴預測
for i in range(h):

    # 將輸入資料轉換成 LSTM 所需的三維格式
    X_input = window.reshape(1, lookback, 1)

    # 預測下一期的標準化差分值
    pred = model.predict(X_input, verbose=0)[0, 0]

    # 儲存預測結果
    fixed_predictions.append(pred)

    # 移除最舊一期，加入最新預測值
    window = np.concatenate((window[1:], np.array([[pred]])), axis=0)

# 將預測結果轉換成陣列
fixed_predictions = np.array(fixed_predictions).reshape(-1, 1)

# 反標準化
fixed_diff = scaler.inverse_transform(fixed_predictions).flatten()

# 取得訓練期間最後一期的 Log MPI
last_log = train["Log_MPI"].iloc[-1]

# 反差分：累加預測差分值
fixed_log = last_log + np.cumsum(fixed_diff)

# 指數反轉換，還原原始 MPI 尺度
lstm_fixed = np.exp(fixed_log)

# 整理預測結果
lstm_fixed_results = pd.DataFrame({"Date": test["Date"].values, "Actual": test["MPI"].values, "LSTM_Fixed": lstm_fixed})

# 顯示預測結果
print(lstm_fixed_results)

# ==========================================
# 繪製固定起點多步預測圖
# ==========================================

plt.figure(figsize=(12, 5))

# 繪製實際值
plt.plot(test["Date"], test["MPI"], color="black", label="Actual")

# 繪製 LSTM 預測值
plt.plot(test["Date"], lstm_fixed, color="red", linestyle="--", label="LSTM Forecast")

plt.title("LSTM Fixed-origin Forecast")
plt.xlabel("Date")
plt.ylabel("MPI")
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 8. LSTM 滾動單步預測
# ==========================================

# 合併訓練集與驗證集的歷史資料
history_scaled = np.concatenate((train_scaled, val_scaled), axis=0)

# 取得最後24期的標準化差分資料
window = history_scaled[-lookback:].copy()

# 建立儲存預測值的容器
rolling_predictions = []

# 設定第一期預測的基準值
last_log = train["Log_MPI"].iloc[-1]

# 逐期進行滾動單步預測
for i in range(h):

    # 調整輸入資料維度
    X_input = window.reshape(1, lookback, 1)

    # 預測下一期標準化差分值
    pred = model.predict(X_input, verbose=0)[0, 0]

    # 反標準化
    pred_diff = scaler.inverse_transform([[pred]])[0, 0]

    # 反差分
    pred_log = last_log + pred_diff

    # 指數反轉換
    pred_mpi = np.exp(pred_log)

    # 儲存預測結果
    rolling_predictions.append(pred_mpi)

    # 預測完成後，加入當期實際觀測值
    window = np.concatenate((window[1:], test_scaled[i:i+1]), axis=0)

    # 更新下一期預測的基準值
    last_log = test["Log_MPI"].iloc[i]

# 轉換成陣列
lstm_rolling = np.array(rolling_predictions)

# 整理預測結果
lstm_rolling_results = pd.DataFrame({"Date": test["Date"].values, "Actual": test["MPI"].values, "LSTM_Rolling": lstm_rolling})

# 顯示預測結果
print(lstm_rolling_results)

# ==========================================
# 繪製滾動單步預測圖
# ==========================================

plt.figure(figsize=(12, 5))

# 繪製實際值
plt.plot(test["Date"], test["MPI"], color="black", label="Actual")

# 繪製 LSTM 預測值
plt.plot(test["Date"], lstm_rolling, color="red", linestyle="--", label="LSTM Forecast")

plt.title("LSTM Rolling One-step Forecast")
plt.xlabel("Date")
plt.ylabel("MPI")
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 9. 模型績效評估
# ==========================================

from sklearn.metrics import mean_absolute_error, mean_squared_error

# 重新讀取原始資料，保留差分前的完整訓練集
original_data = pd.read_csv(r"LSTM_Data.csv")

# 按照時間順序排列
original_data = original_data.sort_values("Date")

# 取得原始訓練集的 MPI
original_train = original_data.loc[original_data["Set"] == "Train", "MPI"].to_numpy()

# 計算 MASE 的分母（季節週期為12）
mase_scale = np.mean(np.abs(original_train[12:] - original_train[:-12]))

# 取得測試集實際值
actual = test["MPI"].to_numpy()

# 建立績效評估函數
def evaluate_model(actual, predicted):

    # 計算 MAE
    mae = mean_absolute_error(actual, predicted)

    # 計算 RMSE
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    # 計算 MAPE
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100

    # 計算 MASE
    mase = mae / mase_scale

    return mae, rmse, mape, mase

# 計算 LSTM 固定起點預測績效
fixed_metrics = evaluate_model(actual, lstm_fixed)

# 計算 LSTM 滾動單步預測績效
rolling_metrics = evaluate_model(actual, lstm_rolling)

# 建立 LSTM 績效比較表
lstm_performance = pd.DataFrame([["LSTM", "Fixed", *fixed_metrics], ["LSTM", "Rolling", *rolling_metrics]], columns=["Model", "Method", "MAE", "RMSE", "MAPE", "MASE"])

# 合併 R 語言的 Naive、SARIMA 績效結果
final_performance = pd.concat([performance_table, lstm_performance], ignore_index=True)

# 分別依照預測方法及 RMSE 排序
final_performance = final_performance.sort_values(["Method", "RMSE"]).reset_index(drop=True)

# 顯示 MASE 分母
print("MASE Scale:", mase_scale)

# 顯示最終模型績效比較表
print(final_performance.round(4).to_string(index=False))

# ==========================================
# 10. 三種模型整合比較
# ==========================================

# 確認 R 與 Python 的測試日期一致
assert np.array_equal(forecast_results["Date"].to_numpy(), test["Date"].to_numpy())

# 加入 LSTM 預測結果
forecast_results["LSTM_Fixed"] = lstm_fixed
forecast_results["LSTM_Rolling"] = lstm_rolling

# ==========================================
# 固定起點多步預測比較圖
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(forecast_results["Date"], forecast_results["Actual"], color="black", linewidth=2, label="Actual")

plt.plot(forecast_results["Date"], forecast_results["Naive_Fixed"], color="gray", linestyle="--", label="Naive")

plt.plot(forecast_results["Date"], forecast_results["SARIMA_Fixed"], color="blue", linestyle="--", label="SARIMA")

plt.plot(forecast_results["Date"], forecast_results["LSTM_Fixed"], color="red", linestyle="--", label="LSTM")

plt.title("Fixed-origin Multi-step Forecast Comparison")
plt.xlabel("Date")
plt.ylabel("MPI")
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 滾動單步預測比較圖
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(forecast_results["Date"], forecast_results["Actual"], color="black", linewidth=2, label="Actual")

plt.plot(forecast_results["Date"], forecast_results["Naive_Rolling"], color="gray", linestyle="--", label="Naive")

plt.plot(forecast_results["Date"], forecast_results["SARIMA_Rolling"], color="blue", linestyle="--", label="SARIMA")

plt.plot(forecast_results["Date"], forecast_results["LSTM_Rolling"], color="red", linestyle="--", label="LSTM")

plt.title("Rolling One-step Forecast Comparison")
plt.xlabel("Date")
plt.ylabel("MPI")
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 匯出最終研究結果
# ==========================================

# 匯出三種模型的預測結果
forecast_results.to_csv(r"Final_Forecast_Results.csv", index=False)

# 匯出模型績效比較表
final_performance.to_csv(r"Final_Model_Performance.csv", index=False)

print("最終研究結果已匯出")
