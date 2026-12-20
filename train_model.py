"""Shawn D. Jones | ANA 680 | Week 2 – Model deployment."""
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from xgboost import XGBClassifier
from schema import FEATURES

ROOT = Path(__file__).resolve().parent


def train():
    columns = ["Patient_ID", *FEATURES, "Class"]
    raw = pd.read_csv(ROOT / "data/Breast_Cancer_Data.csv", header=None,
                      names=columns, na_values="?")
    clean = raw.apply(pd.to_numeric, errors="raise").dropna()
    X = clean[FEATURES]
    y = (clean["Class"].astype(int) == 4).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    model = XGBClassifier(n_estimators=100, random_state=42,
                          n_jobs=1, eval_metric="logloss")
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {
        "algorithm": "XGBoost", "records_raw": len(raw),
        "records_complete": len(clean), "training_records": len(X_train),
        "test_records": len(X_test), "random_state": 42,
        "accuracy": float(accuracy_score(y_test, prediction)),
        "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
        "label_order": ["Benign (2)", "Malignant (4)"],
    }
    (ROOT / "models").mkdir(exist_ok=True)
    with (ROOT / "models/breast_cancer_model.pkl").open("wb") as f:
        pickle.dump(model, f)
    (ROOT / "models/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train()
