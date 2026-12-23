# 資料視覺化與高維度資料探索
Data Visualization & Dimensionality Reduction

機器學習課程作品（Week 02）。以課堂教材為基礎，整合資料視覺化、探索性資料分析與降維方法，並延伸量化比較。

## 分析內容
- 金融資料視覺化：2024 年 TSLA 與 NVDA 報酬率及波動度。
- Palmer Penguins：缺失值、敘述統計及群組比較。
- PCA：標準化前後比較與解釋變異比例。
- t-SNE：乳癌資料的 perplexity 敏感度分析。
- UMAP：手寫數字資料與 PCA、t-SNE 的比較。

## 主要結果
標準化後 PCA 前兩個主成分累積解釋 88.157% 的變異。

| 方法 | Trustworthiness (k=10) |
|---|---:|
| PCA | 0.830003 |
| t-SNE | 0.992630 |
| UMAP | 0.988156 |

本次手寫數字分析中，t-SNE 的局部結構保留程度最高，PCA 運算最快。結果依資料、參數與執行環境而異。

## 資料來源與工具
Yahoo Finance、Palmer Penguins、scikit-learn breast cancer 與 digits 資料集。使用 Python、Pandas、Matplotlib、Seaborn、scikit-learn、UMAP。

本作品為課堂教材整理與延伸分析，非宣稱原始教材為自行開發。
