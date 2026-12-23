"""Evaluate the attrition model and draw the README charts: python evaluate.py

The alternative threshold is chosen on out-of-fold training predictions, so the test set is only used for scoring.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import load, new_model, split

DOCS = Path("docs")
DOCS.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, GREY = "#1E40AF", "#EA580C", "#94A3B8"

X, y, _ = load()
X_train, X_test, y_train, y_test = split(X, y)
oof = cross_val_predict(new_model(), X_train, y_train, cv=5, method="predict_proba")[:, 1]
grid = np.arange(0.2, 0.71, 0.01)
tuned = float(grid[np.argmax([f1_score(y_train, oof >= t) for t in grid])])

forest = new_model().fit(X_train, y_train)
p = forest.predict_proba(X_test)[:, 1]
logit = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X_train, y_train)
p_logit = logit.predict_proba(X_test)[:, 1]


def at(probs, t):
    pred = probs >= t
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())
    return {"threshold": round(t, 2), "accuracy": round(float((pred == y_test).mean()), 4),
            "precision": round(precision_score(y_test, pred), 4), "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4), "caught": tp, "missed": fn, "false_alarms": fp}


results = {
    "test_employees": len(y_test), "test_leavers": int(y_test.sum()),
    "always_stays_accuracy": round(DummyClassifier().fit(X_train, y_train).score(X_test, y_test), 4),
    "random_forest": {"roc_auc": round(roc_auc_score(y_test, p), 4), "average_precision": round(average_precision_score(y_test, p), 4),
                      "default": at(p, 0.5), "tuned": at(p, tuned)},
    "logistic_regression": {"roc_auc": round(roc_auc_score(y_test, p_logit), 4),
                            "average_precision": round(average_precision_score(y_test, p_logit), 4), "default": at(p_logit, 0.5)},
}
(DOCS / "metrics.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
for probs, name, colour in ((p, "Random Forest", BLUE), (p_logit, "Logistic regression", ORANGE)):
    fpr, tpr, _ = roc_curve(y_test, probs)
    a.plot(fpr, tpr, color=colour, lw=2, label=f"{name} (AUC {roc_auc_score(y_test, probs):.3f})")
    pr, rc, _ = precision_recall_curve(y_test, probs)
    b.plot(rc, pr, color=colour, lw=2, label=f"{name} (AP {average_precision_score(y_test, probs):.3f})")
a.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
b.axhline(y_test.mean(), ls="--", color=GREY, lw=1)
a.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
b.set(title="Precision and recall for leavers", xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
a.legend(frameon=False, loc="lower right", fontsize=9)
b.legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(DOCS / "curves.png")

fig, ax = plt.subplots(figsize=(8, 4))
ts = np.arange(0.2, 0.71, 0.01)
ax.plot(ts, [recall_score(y_test, p >= t) for t in ts], color=BLUE, lw=2, label="Recall: share of leavers caught")
ax.plot(ts, [precision_score(y_test, p >= t, zero_division=0) for t in ts], color=ORANGE, lw=2, label="Precision: share of alerts that are right")
for t, name in ((0.5, "default"), (tuned, "tuned on\ntraining data")):
    ax.axvline(t, ls="--", color=GREY, lw=1)
    ax.text(t + 0.005, 0.99, f"{name} {t:.2f}", fontsize=9, va="top", color="#475569")
ax.set(title="Lowering the threshold catches more leavers but raises false alarms", xlabel="Decision threshold", ylim=(0, 1.02))
ax.legend(frameon=False, loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(DOCS / "threshold.png")

order = np.argsort(forest.feature_importances_)[-10:]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh([X.columns[i] for i in order], forest.feature_importances_[order], color=BLUE)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set(title="Ten most used features", xlabel="Share of the model's decisions")
fig.tight_layout()
fig.savefig(DOCS / "importance.png")
