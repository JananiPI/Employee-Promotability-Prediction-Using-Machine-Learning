"""
train_model.py
---------------
Trains and evaluates the Employee Promotability Prediction model.

Steps:
1. Load data/employee_data.csv
2. Preprocess (encode categoricals, scale numerics)
3. Train a RandomForestClassifier (handles class imbalance with
   class_weight="balanced")
4. Evaluate with accuracy, precision, recall, F1, ROC-AUC, confusion matrix
5. Save the trained pipeline + feature importance plot + metrics

Run:
    python train_model.py
Outputs:
    model/promotability_model.pkl   (full sklearn Pipeline, ready for inference)
    model/metrics.json
    model/feature_importance.png
    model/confusion_matrix.png
"""

import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ #
# 1. Load data
# ------------------------------------------------------------------ #
df = pd.read_csv("data/employee_data.csv")

TARGET = "promotable"
DROP_COLS = ["employee_id"]

X = df.drop(columns=DROP_COLS + [TARGET])
y = df[TARGET]

categorical_cols = X.select_dtypes(include="object").columns.tolist()
numeric_cols = X.select_dtypes(exclude="object").columns.tolist()

print("Categorical features:", categorical_cols)
print("Numeric features:", numeric_cols)

# ------------------------------------------------------------------ #
# 2. Train / test split
# ------------------------------------------------------------------ #
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------------ #
# 3. Preprocessing + model pipeline
# ------------------------------------------------------------------ #
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

pipeline.fit(X_train, y_train)

# ------------------------------------------------------------------ #
# 4. Evaluation
# ------------------------------------------------------------------ #
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1_score": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
}

print("\n===== MODEL PERFORMANCE =====")
for k, v in metrics.items():
    print(f"{k:>10}: {v}")

print("\nClassification report:\n", classification_report(y_test, y_pred))

with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# ------------------------------------------------------------------ #
# 5. Confusion matrix plot
# ------------------------------------------------------------------ #
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Promotable", "Promotable"])
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png", dpi=150)
plt.close()

# ------------------------------------------------------------------ #
# 6. Feature importance plot
# ------------------------------------------------------------------ #
ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
cat_feature_names = list(ohe.get_feature_names_out(categorical_cols))
all_feature_names = numeric_cols + cat_feature_names

importances = pipeline.named_steps["classifier"].feature_importances_
imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
imp_df = imp_df.sort_values("importance", ascending=False).head(15)

plt.figure(figsize=(8, 6))
sns.barplot(data=imp_df, x="importance", y="feature", color="#4C72B0")
plt.title("Top 15 Feature Importances - Employee Promotability Model")
plt.xlabel("Importance")
plt.ylabel("")
plt.tight_layout()
plt.savefig("model/feature_importance.png", dpi=150)
plt.close()

# ------------------------------------------------------------------ #
# 7. Save trained pipeline + column metadata
# ------------------------------------------------------------------ #
joblib.dump(pipeline, "model/promotability_model.pkl")

column_meta = {
    "numeric_cols": numeric_cols,
    "categorical_cols": categorical_cols,
    "categorical_options": {c: sorted(df[c].unique().tolist()) for c in categorical_cols},
    "numeric_ranges": {
        c: [float(df[c].min()), float(df[c].max())] for c in numeric_cols
    },
}
with open("model/column_meta.json", "w") as f:
    json.dump(column_meta, f, indent=2)

print("\nSaved model/promotability_model.pkl, metrics.json, column_meta.json, and plots.")
