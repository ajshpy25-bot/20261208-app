import seaborn as sns
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢", layout="wide")
st.title("🚢 Titanic 生存預測")
st.caption("使用 seaborn Titanic 資料集訓練機器學習模型，並透過互動表單預測乘客生存機率。")

FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]


@st.cache_data
def load_and_clean_data():
    """讀取 seaborn 內建 Titanic 資料，整理模型與視覺化所需欄位。"""
    df = sns.load_dataset("titanic")
    df = df[FEATURES + ["survived"]].copy()

    # 統一類別欄位格式，並處理不合理數值。
    df["sex"] = df["sex"].astype("string").str.strip().str.lower()
    df["embarked"] = df["embarked"].astype("string").str.strip().str.upper()
    df.loc[~df["sex"].isin(["male", "female"]), "sex"] = pd.NA
    df.loc[~df["embarked"].isin(["C", "Q", "S"]), "embarked"] = pd.NA
    df.loc[df["age"] < 0, "age"] = pd.NA
    df.loc[df["fare"] < 0, "fare"] = pd.NA
    df.loc[~df["pclass"].isin([1, 2, 3]), "pclass"] = pd.NA

    # 目標欄位缺失的資料無法用於監督式學習。
    df = df.dropna(subset=["survived"])
    df["survived"] = df["survived"].astype(int)
    return df


@st.cache_resource
def train_model(data):
    X = data[FEATURES].copy()
    y = data["survived"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300, max_depth=7, min_samples_leaf=3,
            random_state=42, class_weight="balanced"
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=["未生存", "生存"], output_dict=True
    )
    return model, accuracy, report


data = load_and_clean_data()
model, accuracy, report = train_model(data)

st.subheader("一、資料概況與重要欄位視覺化")
col1, col2, col3 = st.columns(3)
col1.metric("資料筆數", f"{len(data):,}")
col2.metric("生存比例", f"{data['survived'].mean():.1%}")
col3.metric("測試集準確率", f"{accuracy:.1%}")

chart1, chart2 = st.columns(2)
with chart1:
    st.markdown("**不同性別的生存率**")
    survival_by_sex = data.groupby("sex", observed=True)["survived"].mean().rename("生存率")
    st.bar_chart(survival_by_sex)
with chart2:
    st.markdown("**不同船艙等級的生存率**")
    survival_by_class = data.groupby("pclass")["survived"].mean().rename("生存率")
    survival_by_class.index = [f"{int(x)} 等艙" for x in survival_by_class.index]
    st.bar_chart(survival_by_class)

chart3, chart4 = st.columns(2)
with chart3:
    st.markdown("**年齡分布（依生存結果）**")
    fig, ax = plt.subplots()
    for label, group in data.groupby("survived"):
        group["age"].dropna().plot(
            kind="hist", bins=20, alpha=0.55, ax=ax,
            label="生存" if label == 1 else "未生存"
        )
    ax.set_xlabel("Age")
    ax.set_ylabel("人數")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
with chart4:
    st.markdown("**登船港口的生存率**")
    survival_by_port = data.groupby("embarked", observed=True)["survived"].mean().rename("生存率")
    st.bar_chart(survival_by_port)

with st.expander("查看清理後資料與模型評估"):
    st.dataframe(data.head(20), use_container_width=True)
    st.write(f"測試集準確率：**{accuracy:.3f}**")
    st.write("分類報告")
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

st.divider()
st.subheader("二、輸入乘客資料，預測生存機率")
st.write("請填寫下方乘客資訊，再按下「開始預測」。")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        pclass = st.selectbox("船艙等級", [1, 2, 3], index=2)
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=29.0, step=1.0)
    with c2:
        sibsp = st.number_input("同行兄弟姊妹／配偶數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
    with c3:
        fare = st.number_input("船票費用（英鎊）", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
        embarked_label = st.selectbox("登船港口", ["南安普敦（S）", "瑟堡（C）", "皇后鎮（Q）"])
    submitted = st.form_submit_button("🔮 開始預測", type="primary", use_container_width=True)

if submitted:
    embarked_code = {
        "南安普敦（S）": "S",
        "瑟堡（C）": "C",
        "皇后鎮（Q）": "Q",
    }[embarked_label]
    passenger = pd.DataFrame([{
        "pclass": pclass,
        "sex": "female" if sex_label == "女性" else "male",
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embarked": embarked_code,
    }])
    probability = model.predict_proba(passenger)[0][1]
    prediction = int(probability >= 0.5)

    if prediction == 1:
        st.success(f"模型預測：較可能生存（生存機率 {probability:.1%}）")
    else:
        st.warning(f"模型預測：較可能未生存（生存機率 {probability:.1%}）")
    st.progress(float(probability), text=f"生存機率：{probability:.1%}")

st.caption("注意：此專案為教學示範，預測結果僅反映訓練資料與模型假設，不代表真實個人結果。")
