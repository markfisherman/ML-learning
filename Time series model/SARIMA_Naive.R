#讀取資料
 # 請在本專案資料夾執行
data <- read.csv(
  "MPI.csv",
  header = TRUE,
  check.names = FALSE
)

#資料預處理
data <- data[, c("資料期(民國年)", "統計值(指數)")]
colnames(data) <- c("Date", "MPI")
head(data)
data$Date <- as.Date(
  sprintf("%04d-%02d-01",
          data$Date %/% 100 + 1911,
          data$Date %% 100)
)
data <- data[order(data$Date), ]
head(data)
colSums(is.na(data))
sum(duplicated(data$Date))
dim(data)

# ==========================================
# 1. 建立時間序列物件
# ==========================================

MPI_ts <- ts(data$MPI,
             start = c(1982, 1),  # 起始時間：1982年1月
             frequency = 12)      # 月資料，每年12期

# 檢查時間序列基本資訊
start(MPI_ts)      # 起始時間
end(MPI_ts)        # 結束時間
frequency(MPI_ts)  # 資料頻率
length(MPI_ts)     # 資料筆數


# ==========================================
# 2. 資料切分
# ==========================================

# 訓練集：1982年1月至2024年11月
train <- window(MPI_ts, end = c(2024, 11))

# 測試集：2024年12月至2026年11月
test <- window(MPI_ts, start = c(2024, 12))

# 檢查訓練集與測試集筆數
length(train)
length(test)

# ==========================================
# 3. 探索性資料分析（EDA）
# ==========================================

#  敘述統計
summary(train)  # 基本敘述統計量
mean(train)     # 平均數
sd(train)       # 標準差
var(train)      # 變異數
IQR(train)      # 四分位距

#  時間序列圖
plot(train,
     main = "Taiwan Manufacturing Production Index",
     xlab = "Year",
     ylab = "MPI",
     col = "steelblue",
     lwd = 2)

#  設定繪圖區域為一列兩欄
par(mfrow = c(1, 2))

#  直方圖：觀察資料分布
hist(train,
     main = "Histogram of MPI",
     xlab = "MPI",
     col = "lightblue",
     border = "white")

#  盒鬚圖：觀察資料離散程度
boxplot(train,
        main = "Boxplot of MPI",
        ylab = "MPI",
        col = "lightblue")

#  恢復預設繪圖設定
par(mfrow = c(1, 1))

# ==========================================
# 4. 資料轉換（Data Transformation）
# ==========================================

library(forecast)

#  估計 Box-Cox 轉換的 Lambda
lambda <- BoxCox.lambda(train, method = "guerrero")
print(lambda)

#  進行 Box-Cox 轉換
train_bc <- BoxCox(train, lambda)

#  進行 Log 轉換
train_log <- log(train)

#  設定繪圖區域為三列一欄
par(mfrow = c(3, 1))

# 原始時間序列
plot(train,
     main = "Original Time Series",
     xlab = "Year",
     ylab = "MPI",
     col = "steelblue")

# Box-Cox 轉換後的時間序列
plot(train_bc,
     main = "Box-Cox Transformation",
     xlab = "Year",
     ylab = "Transformed MPI",
     col = "steelblue")

# Log 轉換後的時間序列
plot(train_log,
     main = "Log Transformation",
     xlab = "Year",
     ylab = "Log(MPI)",
     col = "steelblue")

#  恢復預設繪圖設定
par(mfrow = c(1, 1))

# ==========================================
# 5.定態檢定（Stationarity Test）
# ==========================================

library(forecast)
library(tseries)

#  採用 Log 轉換
train_log <- log(train)

#  ADF 檢定
# H0：存在單根
adf.test(train_log)

#  KPSS 檢定（水準定態）
# H0：資料為水準定態
kpss.test(train_log, null = "Level")

#  KPSS 檢定（趨勢定態）
# H0：資料為趨勢定態
kpss.test(train_log, null = "Trend")

#  進行一階差分
train_diff <- diff(train_log, differences = 1)

#  繪製一階差分後的時間序列圖
plot(train_diff,
     main = "First Difference of Log MPI",
     xlab = "Year",
     ylab = "Differenced Log MPI",
     col = "steelblue")

# 加入水平參考線
abline(h = 0, col = "red", lty = 2)

#  對一階差分後的資料進行 ADF 檢定
adf.test(train_diff)

#  對一階差分後的資料進行 KPSS 檢定
kpss.test(train_diff, null = "Level")

#  輔助判斷建議差分階數
ndiffs(train_log, test = "adf")
ndiffs(train_log, test = "kpss")

# ==========================================
# 6.模型識別（Model Identification）
# ==========================================

library(forecast)
library(TSA)

#  恢復預設繪圖區域
par(mfrow = c(1, 1))

#  將繪圖區域設定為兩列一欄
par(mfrow = c(2, 1))

#  繪製自我相關函數圖（ACF）
# 用於輔助判斷 MA 階數 q
acf(train_diff,
    lag.max = 36,
    main = "ACF of Differenced Log MPI")

#  繪製偏自我相關函數圖（PACF）
# 用於輔助判斷 AR 階數 p
pacf(train_diff,
     lag.max = 36,
     main = "PACF of Differenced Log MPI")

#  恢復預設繪圖區域
par(mfrow = c(1, 1))

#  延伸自我相關函數（EACF）
# 用於輔助識別 ARMA(p,q) 模型
TSA::eacf(train_diff,
          ar.max = 7,
          ma.max = 7)

# ==========================================
# 7.ARIMA 候選模型與 MLE 參數估計
# ==========================================

library(forecast)

# method = "ML"：最大概似估計法
# seasonal = c(0, 0, 0)：不加入季節性項
# include.drift = TRUE：加入漂移項

#  ARIMA(0,1,1)
fit1 <- Arima(train_log,
              order = c(0, 1, 1),
              seasonal = c(0, 0, 0),
              method = "ML",
              include.drift = TRUE)

#  ARIMA(0,1,2)
fit2 <- Arima(train_log,
              order = c(0, 1, 2),
              seasonal = c(0, 0, 0),
              method = "ML",
              include.drift = TRUE)

#  ARIMA(1,1,2)
fit3 <- Arima(train_log,
              order = c(1, 1, 2),
              seasonal = c(0, 0, 0),
              method = "ML",
              include.drift = TRUE)

#  ARIMA(1,1,3)
fit4 <- Arima(train_log,
              order = c(1, 1, 3),
              seasonal = c(0, 0, 0),
              method = "ML",
              include.drift = TRUE)

#  ARIMA(2,1,0)
fit5 <- Arima(train_log,
              order = c(2, 1, 0),
              seasonal = c(0, 0, 0),
              method = "ML",
              include.drift = TRUE)


# 查看各候選模型的估計結果
summary(fit1)
summary(fit2)
summary(fit3)
summary(fit4)
summary(fit5)

# ==========================================
# 8.ARIMA 模型診斷（Model Diagnostics）
# ==========================================

library(forecast)

#  繪製五個候選模型的殘差 ACF 圖
par(mfrow = c(3, 2))

acf(residuals(fit1), lag.max = 36,
    main = "Residual ACF: ARIMA(0,1,1)")

acf(residuals(fit2), lag.max = 36,
    main = "Residual ACF: ARIMA(0,1,2)")

acf(residuals(fit3), lag.max = 36,
    main = "Residual ACF: ARIMA(1,1,2)")

acf(residuals(fit4), lag.max = 36,
    main = "Residual ACF: ARIMA(1,1,3)")

acf(residuals(fit5), lag.max = 36,
    main = "Residual ACF: ARIMA(2,1,0)")

# 恢復預設繪圖區域
par(mfrow = c(1, 1))

#  Ljung-Box 檢定
# lag = 24：檢查前24期的自我相關
# fitdf = p + q：調整模型自由度

lb1 <- Box.test(residuals(fit1),
                lag = 24, type = "Ljung-Box",
                fitdf = 1)

lb2 <- Box.test(residuals(fit2),
                lag = 24, type = "Ljung-Box",
                fitdf = 2)

lb3 <- Box.test(residuals(fit3),
                lag = 24, type = "Ljung-Box",
                fitdf = 3)

lb4 <- Box.test(residuals(fit4),
                lag = 24, type = "Ljung-Box",
                fitdf = 4)

lb5 <- Box.test(residuals(fit5),
                lag = 24, type = "Ljung-Box",
                fitdf = 2)

#  整理五個模型的檢定結果
diagnostic_table <- data.frame(
  Model = c("ARIMA(0,1,1)",
            "ARIMA(0,1,2)",
            "ARIMA(1,1,2)",
            "ARIMA(1,1,3)",
            "ARIMA(2,1,0)"),
  
  Statistic = c(lb1$statistic,
                lb2$statistic,
                lb3$statistic,
                lb4$statistic,
                lb5$statistic),
  
  P_value = c(lb1$p.value,
              lb2$p.value,
              lb3$p.value,
              lb4$p.value,
              lb5$p.value)
)

#  判斷是否通過 Ljung-Box 檢定
diagnostic_table$Result <- ifelse(
  diagnostic_table$P_value > 0.05,
  "Pass", "Fail"
)

#  顯示模型診斷結果
print(diagnostic_table)

# ==========================================
# 9.第一次模型修正（First Model Revision）
# ==========================================

library(forecast)

#  加入季節性 AR(1)
fit6 <- Arima(train_log,
              order = c(0, 1, 2),
              seasonal = c(1, 0, 0),
              method = "ML",
              include.drift = TRUE)

#  加入季節性 MA(1)
fit7 <- Arima(train_log,
              order = c(0, 1, 2),
              seasonal = c(0, 0, 1),
              method = "ML",
              include.drift = TRUE)

#  同時加入季節性 AR(1) 與 MA(1)
fit8 <- Arima(train_log,
              order = c(0, 1, 2),
              seasonal = c(1, 0, 1),
              method = "ML",
              include.drift = TRUE)

#  查看參數估計結果
summary(fit6)
summary(fit7)
summary(fit8)

#  繪製修正後的殘差 ACF 圖
par(mfrow = c(3, 1))

acf(residuals(fit6), lag.max = 36,
    main = "Residual ACF: ARIMA(0,1,2)(1,0,0)[12]")

acf(residuals(fit7), lag.max = 36,
    main = "Residual ACF: ARIMA(0,1,2)(0,0,1)[12]")

acf(residuals(fit8), lag.max = 36,
    main = "Residual ACF: ARIMA(0,1,2)(1,0,1)[12]")

# 恢復預設繪圖設定
par(mfrow = c(1, 1))

#  Ljung-Box 檢定
# 季節性模型的 fitdf = p + q + P + Q

lb6 <- Box.test(residuals(fit6),
                lag = 24, type = "Ljung-Box",
                fitdf = 3)

lb7 <- Box.test(residuals(fit7),
                lag = 24, type = "Ljung-Box",
                fitdf = 3)

lb8 <- Box.test(residuals(fit8),
                lag = 24, type = "Ljung-Box",
                fitdf = 4)

#  整理模型比較結果
revision_table <- data.frame(
  Model = c("ARIMA(0,1,2)",
            "ARIMA(0,1,2)(1,0,0)[12]",
            "ARIMA(0,1,2)(0,0,1)[12]",
            "ARIMA(0,1,2)(1,0,1)[12]"),
  
  AICc = c(fit2$aicc, fit6$aicc,
           fit7$aicc, fit8$aicc),
  
  BIC = c(fit2$bic, fit6$bic,
          fit7$bic, fit8$bic),
  
  P_value = c(lb2$p.value, lb6$p.value,
              lb7$p.value, lb8$p.value)
)

#  判斷是否通過殘差診斷
revision_table$Result <- ifelse(
  revision_table$P_value > 0.05,
  "Pass", "Fail"
)

#  顯示模型比較表
print(revision_table)

# ==========================================
# 10.第二次模型修正（Model Revision）
# ==========================================

library(forecast)

#  增加非季節性 AR 項
fit9 <- Arima(train_log,
              order = c(1, 1, 2),
              seasonal = c(0, 0, 1),
              method = "ML",
              include.drift = TRUE)

#  將 MA 階數增加至 3
fit10 <- Arima(train_log,
               order = c(0, 1, 3),
               seasonal = c(0, 0, 1),
               method = "ML",
               include.drift = TRUE)

#  將 MA 階數增加至 4
fit11 <- Arima(train_log,
               order = c(0, 1, 4),
               seasonal = c(0, 0, 1),
               method = "ML",
               include.drift = TRUE)

#  同時增加 AR 與 MA 項
fit12 <- Arima(train_log,
               order = c(1, 1, 3),
               seasonal = c(0, 0, 1),
               method = "ML",
               include.drift = TRUE)

#  將候選模型放入清單
models <- list(
  fit7 = fit7,
  fit8 = fit8,
  fit9 = fit9,
  fit10 = fit10,
  fit11 = fit11,
  fit12 = fit12
)

#  設定 Ljung-Box 自由度調整值
# fitdf = p + q + P + Q
fit_df <- c(3, 4, 4, 4, 5, 5)

#  進行 Ljung-Box 檢定
lb_results <- lapply(seq_along(models), function(i) {
  Box.test(residuals(models[[i]]),
           lag = 24,
           type = "Ljung-Box",
           fitdf = fit_df[i])
})

#  建立模型比較表
comparison_table <- data.frame(
  Model = names(models),
  AIC = sapply(models, function(x) x$aic),
  AICc = sapply(models, function(x) x$aicc),
  BIC = sapply(models, function(x) x$bic),
  P_value = sapply(lb_results, function(x) x$p.value)
)

#  判斷是否通過殘差診斷
comparison_table$Result <- ifelse(
  comparison_table$P_value > 0.05,
  "Pass", "Fail"
)

#  依照 AICc 由小到大排序
comparison_table <- comparison_table[
  order(comparison_table$AICc), ]

print(comparison_table)

#  繪製各模型的殘差 ACF 圖
par(mfrow = c(3, 2))

for (i in seq_along(models)) {
  acf(residuals(models[[i]]),
      lag.max = 36,
      main = paste("Residual ACF:", names(models)[i]))
}

#  恢復預設繪圖設定
par(mfrow = c(1, 1))

# ==========================================
# 11.最終 SARIMA 模型確認
# ==========================================

library(forecast)

#  設定最終候選模型
final_model <- fit11

#  查看模型估計結果
summary(final_model)

#  計算參數估計值與標準誤
estimate <- coef(final_model)
se <- sqrt(diag(final_model$var.coef))

#  計算近似 Z 統計量與 p-value
z_value <- estimate / se
p_value <- 2 * pnorm(-abs(z_value))

#  建立參數估計結果表
coef_table <- data.frame(
  Estimate = estimate,
  Std_Error = se,
  Z_value = z_value,
  P_value = p_value
)

# 顯示參數估計結果
print(round(coef_table, 4))

#  恢復預設繪圖區域
par(mfrow = c(1, 1))

#  最終模型殘差診斷
# 包含殘差時間序列圖、ACF 圖、直方圖
# 以及 Ljung-Box 檢定
checkresiduals(final_model, lag = 24)







# ==========================================
# 基準模型（Naive Model）
# ==========================================

library(forecast)

# 1. 設定預測期數
h <- length(test)

# 2. 固定起點多步預測
# 使用訓練集最後一期預測未來24個月
naive_fixed <- naive(train, h = h)$mean

# 3. 滾動單步預測
# 每一期使用前一期的實際值進行預測
naive_rolling <- ts(
  c(tail(train, 1), head(test, -1)),
  start = start(test),
  frequency = 12
)

# 4. 設定繪圖區域
par(mfrow = c(2, 1))

# 5. 固定起點多步預測圖
plot(test,
     main = "Naive: Fixed-origin Forecast",
     xlab = "Year",
     ylab = "MPI",
     col = "black",
     lwd = 2,
     ylim = range(test, naive_fixed))

lines(naive_fixed,
      col = "red",
      lwd = 2,
      lty = 2)

legend("topleft",
       legend = c("Actual", "Forecast"),
       col = c("black", "red"),
       lty = c(1, 2),
       bty = "n")

# 6. 滾動單步預測圖
plot(test,
     main = "Naive: Rolling One-step Forecast",
     xlab = "Year",
     ylab = "MPI",
     col = "black",
     lwd = 2,
     ylim = range(test, naive_rolling))

lines(naive_rolling,
      col = "red",
      lwd = 2,
      lty = 2)

legend("topleft",
       legend = c("Actual", "Forecast"),
       col = c("black", "red"),
       lty = c(1, 2),
       bty = "n")

# 7. 恢復預設繪圖設定
par(mfrow = c(1, 1))

# 8. 整理預測結果
naive_results <- data.frame(
  Date = tail(data$Date, h),
  Actual = as.numeric(test),
  Fixed = as.numeric(naive_fixed),
  Rolling = as.numeric(naive_rolling)
)

# 9. 顯示預測結果
print(naive_results)

# ==========================================
# SARIMA 模型預測
# ==========================================

library(forecast)

# 1. 設定預測期數
h <- length(test)

# 2. 固定起點多步預測
# 使用最終模型一次預測未來24期
sarima_fixed_log <- forecast(final_model, h = h)

# 反轉換：將 Log 預測值還原成原始 MPI 尺度
sarima_fixed <- exp(sarima_fixed_log$mean)

# 3. 滾動單步預測
# 建立儲存預測結果的向量
sarima_rolling <- numeric(h)

for (i in 1:h) {
  
  # 第一個月只使用原始訓練集
  if (i == 1) {
    history <- train
  } else {
    
    # 加入截至前一期為止的實際觀測值
    history <- ts(
      c(as.numeric(train),
        as.numeric(test[1:(i - 1)])),
      start = start(train),
      frequency = 12
    )
  }
  
  # 對歷史資料進行 Log 轉換
  history_log <- log(history)
  
  # 更新模型狀態，但維持原本的模型參數
  rolling_model <- Arima(
    history_log,
    model = final_model
  )
  
  # 預測下一期並還原成原始尺度
  sarima_rolling[i] <- exp(
    forecast(rolling_model, h = 1)$mean[1]
  )
}

# 將滾動預測結果轉換成時間序列物件
sarima_rolling <- ts(
  sarima_rolling,
  start = start(test),
  frequency = 12
)

# 4. 設定繪圖區域
par(mfrow = c(2, 1))

# 5. 固定起點多步預測圖
plot(test,
     main = "SARIMA: Fixed-origin Forecast",
     xlab = "Year",
     ylab = "MPI",
     col = "black",
     lwd = 2,
     ylim = range(test, sarima_fixed))

lines(sarima_fixed,
      col = "red",
      lwd = 2,
      lty = 2)

legend("topleft",
       legend = c("Actual", "Forecast"),
       col = c("black", "red"),
       lty = c(1, 2),
       bty = "n")

# 6. 滾動單步預測圖
plot(test,
     main = "SARIMA: Rolling One-step Forecast",
     xlab = "Year",
     ylab = "MPI",
     col = "black",
     lwd = 2,
     ylim = range(test, sarima_rolling))

lines(sarima_rolling,
      col = "red",
      lwd = 2,
      lty = 2)

legend("topleft",
       legend = c("Actual", "Forecast"),
       col = c("black", "red"),
       lty = c(1, 2),
       bty = "n")

# 7. 恢復預設繪圖設定
par(mfrow = c(1, 1))

# 8. 整理預測結果
sarima_results <- data.frame(
  Date = tail(data$Date, h),
  Actual = as.numeric(test),
  Fixed = as.numeric(sarima_fixed),
  Rolling = as.numeric(sarima_rolling)
)

# 9. 顯示預測結果
print(sarima_results)

# ==========================================
# 預測績效評估（Model Evaluation）
# ==========================================

# 1. 取得測試集實際值
actual <- as.numeric(test)

# 2. 計算 MASE 的尺度基準
# 使用訓練集的季節性 Naive 誤差
mase_scale <- mean(abs(
  diff(as.numeric(train), lag = 12)
))

# 3. 建立績效評估函數
evaluate <- function(actual, predicted) {
  
  # 將預測值轉換成數值向量
  predicted <- as.numeric(predicted)
  
  # 計算預測誤差
  error <- actual - predicted
  
  # 計算四種績效指標
  MAE <- mean(abs(error))
  RMSE <- sqrt(mean(error^2))
  MAPE <- mean(abs(error / actual)) * 100
  MASE <- MAE / mase_scale
  
  # 回傳評估結果
  return(c(MAE = MAE,
           RMSE = RMSE,
           MAPE = MAPE,
           MASE = MASE))
}

# 4. 固定起點多步預測績效
fixed_table <- rbind(
  Naive = evaluate(actual, naive_fixed),
  SARIMA = evaluate(actual, sarima_fixed)
)

# 5. 滾動單步預測績效
rolling_table <- rbind(
  Naive = evaluate(actual, naive_rolling),
  SARIMA = evaluate(actual, sarima_rolling)
)

# 6. 顯示固定起點多步預測結果
cat("Fixed-origin Forecast\n")
print(round(fixed_table, 4))

# 7. 顯示滾動單步預測結果
cat("\nRolling One-step Forecast\n")
print(round(rolling_table, 4))

# 8. 整合所有績效評估結果
performance_table <- data.frame(
  Model = c("Naive", "SARIMA",
            "Naive", "SARIMA"),
  Method = c("Fixed", "Fixed",
             "Rolling", "Rolling"),
  rbind(fixed_table, rolling_table),
  row.names = NULL
)

# 9. 顯示完整績效比較表
print(performance_table)

# ==========================================
# 匯出資料與預測結果
# ==========================================

# 輸出至目前專案資料夾

# 1. 整理測試集與各模型預測結果
forecast_results <- data.frame(
  Date = tail(data$Date, h),
  Actual = as.numeric(test),
  Naive_Fixed = as.numeric(naive_fixed),
  Naive_Rolling = as.numeric(naive_rolling),
  SARIMA_Fixed = as.numeric(sarima_fixed),
  SARIMA_Rolling = as.numeric(sarima_rolling)
)

# 2. 匯出各期預測結果
write.csv(forecast_results,
          "Forecast_Results.csv",
          row.names = FALSE)

# 3. 匯出模型績效比較表
write.csv(performance_table,
          "Model_Performance.csv",
          row.names = FALSE)

# 4. 整理訓練集與測試集
# 保留資料切分標記，供 Python 建模使用
lstm_data <- data.frame(
  Date = data$Date,
  MPI = c(as.numeric(train), as.numeric(test)),
  Set = c(rep("Train", length(train)),
          rep("Test", length(test)))
)

# 5. 匯出 LSTM 建模所需資料
write.csv(lstm_data,
          "LSTM_Data.csv",
          row.names = FALSE)

# 6. 查看檔案儲存位置
getwd()
