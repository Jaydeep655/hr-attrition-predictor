"""Data preparation and training for the attrition model, shared by the app, the evaluation and the tests."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = Path(__file__).parent / "data.csv"
CONSTANT = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]


def load():
    """Return features (text columns label-encoded), the 0/1 target and the fitted encoders."""
    X = pd.read_csv(DATA_PATH).drop(columns=CONSTANT, errors="ignore")
    y = X.pop("Attrition").map({"Yes": 1, "No": 0})
    encoders = {}
    for col in X.select_dtypes(include="object").columns:
        encoders[col] = LabelEncoder()
        X[col] = encoders[col].fit_transform(X[col])
    return X, y, encoders


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def new_model():
    return RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42)


def train():
    X, y, encoders = load()
    X_train, X_test, y_train, y_test = split(X, y)
    model = new_model().fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "report": classification_report(y_test, preds, output_dict=True),
    }
    return {"model": model, "encoders": encoders, "columns": list(X.columns), "metrics": metrics}
