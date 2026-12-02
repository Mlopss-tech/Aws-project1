
import pandas as pd
import numpy as np
import json
import joblib

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load the trained model
model = joblib.load("deployment/model/model.pkl")

# 2. Load expected feature columns
with open("deployment/model/feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# 3. Load current labelled customer data
df = pd.read_csv("monitoring/current_data.csv")

# 4. Separate actual churn labels
y_true = df["Churn"].astype(int)

X = df.drop(columns=["Churn"])

# 5. Apply the same feature encoding used in training
X = pd.get_dummies(X, drop_first=True)

# 6. Match the model's expected feature columns
X = X.reindex(columns=feature_columns, fill_value=0)

# 7. Generate predictions
y_pred = model.predict(X)
y_prob = model.predict_proba(X)[:, 1]

# 8. Calculate current performance
current_metrics = {
    "roc_auc": roc_auc_score(y_true, y_prob),
    "precision": precision_score(y_true, y_pred, zero_division=0),
    "recall": recall_score(y_true, y_pred, zero_division=0),
    "f1_score": f1_score(y_true, y_pred, zero_division=0)
}

# 9. Original model baseline metrics
baseline_metrics = {
    "roc_auc": 0.837146400062001,
    "precision": 0.4968051118210863,
    "recall": 0.8315508021390374,
    "f1_score": 0.622
}

# 10. Compare baseline and current performance
print("\nMODEL PERFORMANCE MONITORING")
print("=" * 55)

results = []

for metric in baseline_metrics:
    baseline = baseline_metrics[metric]
    current = current_metrics[metric]

    difference = current - baseline

    results.append({
        "Metric": metric,
        "Baseline": round(baseline, 4),
        "Current": round(current, 4),
        "Difference": round(difference, 4)
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# 11. Save monitoring results
results_df.to_csv(
    "monitoring/model_performance_report.csv",
    index=False
)

print("\nReport saved to monitoring/model_performance_report.csv")
