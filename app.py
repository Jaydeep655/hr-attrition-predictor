"""HR Analytics: Employee Attrition Predictor.

Trains a Random Forest on the IBM HR Analytics dataset (data.csv) at first
start and serves it as an interactive dashboard.
Run: streamlit run app.py
Dataset: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
"""

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import os
import re

st.set_page_config(page_title="HR Attrition Predictor", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.csv")


@st.cache_resource(show_spinner="Training the model...")
def train_model():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"],
                 errors="ignore")

    target = "Attrition"
    y = df[target].map({"Yes": 1, "No": 0})
    X = df.drop(columns=[target])

    encoders = {}
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
        "report": classification_report(y_test, preds, output_dict=True),
    }

    bundle = {"model": model, "encoders": encoders, "columns": list(X.columns), "metrics": metrics}
    return bundle


st.title("🧑‍💼 HR Attrition Risk Predictor")
st.caption(
    "Predicts employee attrition risk using a Random Forest classifier trained on the "
    "IBM HR Analytics dataset. Adjust the inputs in the sidebar to see the risk update live."
)

if not os.path.exists(DATA_PATH):
    st.warning(
        f"`{DATA_PATH}` not found. Download the IBM HR Attrition dataset from Kaggle, "
        f"save it as `{DATA_PATH}` in this folder, then reload the app."
    )
    st.stop()

bundle = train_model()
model, encoders, columns, metrics = (
    bundle["model"], bundle["encoders"], bundle["columns"], bundle["metrics"]
)

m1, m2, m3 = st.columns(3)
m1.metric("Test accuracy", f"{metrics['accuracy']*100:.1f}%")
m2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
m3.metric("Recall (employees who left)", f"{metrics['report']['1']['recall']*100:.1f}%")
st.caption("Only about 16% of employees in the data left, so accuracy alone is misleading: "
           "always guessing 'stays' would score about 84%. Recall shows how many leavers the model catches.")

df_raw = pd.read_csv(DATA_PATH)
KEY_INPUTS = ["OverTime", "MonthlyIncome", "Age", "JobSatisfaction", "YearsAtCompany",
              "StockOptionLevel", "MaritalStatus", "JobRole"]


def label(col):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col)


def input_widget(col):
    if col in encoders:
        options = list(encoders[col].classes_)
        choice = st.selectbox(label(col), options, index=options.index(df_raw[col].mode()[0]))
        return encoders[col].transform([choice])[0]
    return st.slider(label(col), int(df_raw[col].min()), int(df_raw[col].max()), int(df_raw[col].median()))


inputs = {}
with st.sidebar:
    st.header("Employee")
    for col in KEY_INPUTS:
        inputs[col] = input_widget(col)
    with st.expander("More attributes"):
        for col in columns:
            if col not in inputs:
                inputs[col] = input_widget(col)

proba = float(model.predict_proba(pd.DataFrame([inputs])[columns])[0, 1])
left, right = st.columns([1, 2])
with left:
    st.subheader("Live prediction")
    st.metric("Attrition risk score", f"{proba*100:.1f}%")
    st.progress(proba)
    if proba > 0.5:
        st.error("High risk")
    else:
        st.success("Low risk")
    st.caption("Change the employee in the sidebar and the score updates. The classes are re-weighted "
               "in training, so read this as a relative score, not an exact probability.")
with right:
    st.subheader("Feature importance (top 15)")
    importances = pd.Series(model.feature_importances_, index=[label(c) for c in columns]).nlargest(15)
    st.bar_chart(importances, horizontal=True, height=420)
