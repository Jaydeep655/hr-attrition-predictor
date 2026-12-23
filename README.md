# HR attrition predictor

[![tests](https://github.com/Jaydeep655/hr-attrition-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/Jaydeep655/hr-attrition-predictor/actions/workflows/tests.yml)

**Live demo:** https://jaydeep-hr-attrition.streamlit.app

An interactive dashboard that scores how likely an employee is to leave, using a Random Forest trained on the IBM HR
Analytics dataset (1,470 records). The same model is served as a REST API in
[mlops-deployed-api](https://github.com/Jaydeep655/mlops-deployed-api).

![Dashboard with an employee's risk score and the features behind it](docs/demo.png)

## Results (294 held-out employees, 47 of them leavers)

| Model | ROC-AUC | Accuracy | Leavers caught (recall) | Alerts that are right (precision) |
|---|---|---|---|---|
| Always guess "stays" | 0.500 | 84.0% | 0% | n/a |
| **Random Forest, threshold 0.50 (used in the app)** | **0.786** | **83.3%** | **34.0%** (16) | 47.1% |
| Random Forest, threshold 0.36 | 0.786 | 77.6% | 63.8% (30) | 38.0% |
| Logistic regression, threshold 0.50 | 0.807 | 75.2% | 76.6% (36) | 36.7% |

Only 16% of employees left, so accuracy is misleading: guessing "stays" for everyone beats the model on accuracy and
finds nobody. Recall and precision are the numbers to watch.

![ROC and precision-recall curves](docs/curves.png)

**What this shows**

- The simpler logistic regression ranks employees at least as well as the Random Forest here. With 47 leavers in the
  test set the gap in ROC-AUC (0.02) is small, so I would not call
  that a clear win, but it is also far more precise for its most confident alerts (average precision 0.61 against 0.40).
- The default threshold is too cautious. Lowering it to 0.36, a value picked on training data by cross-validation,
  catches 30 leavers instead of 16, at the price of 49 false alarms instead of 18. Which is better depends on what a
  missed leaver costs compared with an unnecessary conversation.

![Recall and precision at each threshold](docs/threshold.png)

![Ten most used features](docs/importance.png)

## How it works

- `model.py`: drops constant columns, encodes text columns, makes a stratified 80/20 split and trains 300 trees
  (depth 8, at least 5 employees per leaf, balanced class weights).
- `app.py`: Streamlit dashboard; change a profile and the score updates.
- `evaluate.py`: reproduces every number and chart above (`docs/metrics.json`).

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
pip install matplotlib pytest && python evaluate.py && pytest
```

## Limits

The data is fictional and was created by IBM, so the patterns may not hold in a real company. A score like this should
start a conversation, never decide anything about a person.

Data: [IBM HR Analytics Attrition dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
Built by [Jaydeep Dandiwala](https://github.com/Jaydeep655).
