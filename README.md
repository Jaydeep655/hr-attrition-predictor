# HR Attrition Predictor

Interactive dashboard that scores an employee's attrition risk with a Random Forest trained on the IBM HR Analytics dataset (1,470 records).

| Metric (stratified 20% test set) | Value |
|---|---|
| Accuracy | 83.3% |
| ROC-AUC | 0.786 |
| Recall on employees who left | 34.0% |

About 16% of employees in the data left, so always guessing "stays" would score about 84% accuracy. The model uses balanced class weights to catch more leavers; recall is the number to watch.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Data: [IBM HR Analytics Attrition dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (fictional data created by IBM).
