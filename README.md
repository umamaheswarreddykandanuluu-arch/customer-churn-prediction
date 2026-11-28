# Customer Churn Prediction

## Problem
Predict whether a telecom customer may leave, using tenure, monthly charges, total charges, contract type and payment method. The Streamlit interface displays a churn probability and an illustrative HIGH/MEDIUM/LOW risk band.

## Dataset
[Kaggle – Telco Customer Churn by BlastChar](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Download the CSV and place it at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

## Tech stack
Python, pandas, scikit-learn, XGBoost, Streamlit and joblib.

## Model performance
Evaluated on a held-out test set of 1,409 customers (20% of the data, stratified split, random_state=42):

| Metric | Result |
|---|---|
| ROC-AUC | 0.8367 |
| Precision (threshold 0.5) | 0.6528 |
| Recall (threshold 0.5) | 0.5027 |
| F1 (threshold 0.5) | 0.568 |

The model ranks churners well (ROC-AUC) but at the default 0.5 threshold it catches only about half of the customers who actually churn. Lowering the threshold would raise recall at the cost of precision, which is a business decision. The final model is refitted on all 7,043 rows. Reproduce with python model.py.

## Run locally
```bash
pip install -r requirements.txt
python model.py
streamlit run app.py
```

## Live demo
Not deployed yet. After deployment, replace this line with your real Streamlit Community Cloud URL: `https://YOUR-APP-NAME.streamlit.app`.

## UK career relevance
Relevant to customer analytics, telecom analytics, fintech retention, CRM analytics and junior data/AI roles. Discuss the business trade-off between catching likely churners and the cost of unnecessary retention offers.

## Limitations
This compact model intentionally uses only five features so the dashboard remains understandable. The risk bands are illustrative thresholds, not calibrated business policy. Evaluate subgroup performance, calibration and drift before any real deployment.
