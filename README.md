# Titanic 生存預測（Streamlit）

## 專案功能
- 使用 `seaborn.load_dataset("titanic")` 讀取 Titanic 內建資料集。
- 清理類別欄位、處理不合理數值，並保留缺失值交由 sklearn Pipeline 補值。
- 使用 ColumnTransformer、SimpleImputer、OneHotEncoder 與 RandomForestClassifier 建立模型。
- 網頁上方顯示資料概況、生存率與欄位圖表；下方提供乘客資料輸入與生存機率預測。

## 本機執行

建議使用 Python 3.10–3.12。

```bash
# 1. 建立並啟用虛擬環境
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 2. 安裝套件
pip install -r requirements.txt

# 3. 啟動 Streamlit
streamlit run app.py
```

第一次執行時，seaborn 需要下載 Titanic 資料集，因此執行環境必須能連上網路。

## Streamlit Community Cloud 部署
1. 將 `app.py`、`requirements.txt` 與 `README.md` 推送到 GitHub repository。
2. 登入 [Streamlit Community Cloud](https://share.streamlit.io/)。
3. 選擇 **New app**，指定 GitHub repository、branch 與 `app.py`。
4. 按下 **Deploy**。部署環境會依 `requirements.txt` 安裝套件。

## 專案結構

```text
titanic_streamlit_project/
├── app.py
├── requirements.txt
└── README.md
```

## 模型說明
- 特徵：`pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`
- 預測目標：`survived`（0 = 未生存、1 = 生存）
- 缺失值補值與類別編碼都放在 sklearn Pipeline 中，避免訓練／測試資料前處理不一致。
- 測試集採分層抽樣，並顯示準確率與分類報告。
