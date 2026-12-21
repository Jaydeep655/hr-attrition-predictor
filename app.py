"""HR Analytics: Employee Attrition Predictor.

Trains a Random Forest on the IBM HR Analytics dataset (data.csv) at first
start and serves it as an interactive dashboard.
Run: streamlit run app.py
Dataset: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
"""

import altair as alt
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import os
import re

import ui

st.set_page_config(page_title="HR Attrition Predictor", page_icon=":material/groups:", layout="wide")
ui.setup(accent="#1E40AF", soft="#DBEAFE")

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


ui.hero(
    "People analytics",
    "Which employees are at risk of leaving?",
    "A Random Forest trained on the IBM HR Analytics dataset of 1,470 employees. "
    "Change the employee profile on the left and the risk score updates instantly.",
    ["scikit-learn", "Random Forest", "pandas", "Altair", "Streamlit"],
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

df_raw = pd.read_csv(DATA_PATH)
KEY_INPUTS = ["OverTime", "MonthlyIncome", "Age", "JobSatisfaction", "YearsAtCompany",
              "StockOptionLevel", "MaritalStatus", "JobRole"]


def label(col):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col)


def typical(col):
    return df_raw[col].mode()[0] if col in encoders else int(df_raw[col].median())


def reset_profile():
    for col in columns:
        st.session_state[f"in_{col}"] = typical(col)


def input_widget(col):
    key = f"in_{col}"
    st.session_state.setdefault(key, typical(col))
    if col in encoders:
        choice = st.selectbox(label(col), list(encoders[col].classes_), key=key)
        return encoders[col].transform([choice])[0]
    return st.slider(label(col), int(df_raw[col].min()), int(df_raw[col].max()), key=key)


inputs = {}
with st.sidebar:
    st.header("Employee profile")
    ui.hint("Starts as a typical employee. Change any value to see how the risk moves.")
    st.button("Reset to a typical employee", use_container_width=True, on_click=reset_profile)
    st.subheader("Strongest factors")
    for col in KEY_INPUTS:
        inputs[col] = input_widget(col)
    with st.expander(f"All other attributes ({len(columns) - len(KEY_INPUTS)})"):
        for col in columns:
            if col not in inputs:
                inputs[col] = input_widget(col)

proba = float(model.predict_proba(pd.DataFrame([inputs])[columns])[0, 1])
if proba > 0.5:
    band, tone, advice = "High risk", "tone-bad", "Worth a conversation about workload, pay or growth."
elif proba >= 0.35:
    band, tone, advice = "Moderate risk", "tone-warn", "Some warning signs. Keep an eye on this profile."
else:
    band, tone, advice = "Low risk", "tone-good", "Looks similar to employees who stayed."

left, right = st.columns([2, 3], gap="large")
with left:
    st.subheader("Risk for this employee")
    ui.html(
        f'<div class="app-card" role="status" aria-live="polite">'
        f'<p class="app-label">Attrition risk score</p><p class="app-big">{proba:.0%}</p>'
        f'<span class="app-pill {tone}">{band}</span>'
        f'<div class="app-meter" role="img" aria-label="Risk score {proba:.0%}">'
        f'<span style="width:{proba:.1%}"></span></div>'
        f'<p class="app-hint">{advice}</p></div>'
    )
    ui.hint("Bands: low under 35%, moderate 35 to 50%, high above 50%. Classes were re-weighted in training, "
            "so read this as a relative score, not an exact probability.")
with right:
    st.subheader("What drives the prediction")
    imp = (pd.DataFrame({"Feature": [label(c) for c in columns], "Importance": model.feature_importances_})
           .nlargest(12, "Importance"))
    chart = (
        alt.Chart(imp)
        .mark_bar(color="#1E40AF", cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X("Importance:Q", title="Share of the model's decisions", axis=alt.Axis(format="%", grid=True)),
            y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".1%")],
        )
        .properties(height=380)
        .configure_axis(labelFont="IBM Plex Sans", titleFont="IBM Plex Sans", labelFontSize=13,
                        gridColor="#E2E8F0", domain=False, labelColor="#334155", titleColor="#475569")
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, use_container_width=True)

st.subheader("How good is the model?")
m1, m2, m3 = st.columns(3)
m1.metric("Accuracy on held-out employees", f"{metrics['accuracy']*100:.1f}%")
m2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
m3.metric("Leavers caught (recall)", f"{metrics['report']['1']['recall']*100:.1f}%")
ui.hint("Only about 16% of employees in the data left, so accuracy alone is misleading: always guessing "
        "'stays' would score about 84%. Recall shows how many of the real leavers the model flags.")

ui.footer("hr-attrition-predictor")
