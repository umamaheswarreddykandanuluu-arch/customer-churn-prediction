from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "churn_pipeline.joblib"
METRICS_PATH = ROOT / "model_metrics.json"

FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "PaymentMethod"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "PaymentMethod"]

def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA}\nDownload the Kaggle Telco Customer Churn CSV "
            "and place it in the data/ folder with the original filename."
        )

    df = pd.read_csv(DATA)
    required = FEATURES + ["Churn"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    X = df[FEATURES].copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn target must contain only 'Yes' and 'No'.")

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL)
    ])
    model = XGBClassifier(
        n_estimators=350, max_depth=4, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.5, eval_metric="logloss",
        random_state=42, n_jobs=4
    )
    pipeline = Pipeline([("preprocess", prep), ("classifier", model)])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "test_rows": int(len(y_test)),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "precision_at_0_5": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall_at_0_5": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_at_0_5": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "features": FEATURES,
        "note": "Hold-out metrics from this run; results can vary with data and library versions."
    }
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved model: {MODEL_PATH}")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
