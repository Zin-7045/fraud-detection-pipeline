# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # Model Training with PaySim Dataset
#
# Training Isolation Forest, XGBoost on PaySim financial transaction data.
# LSTM is skipped — PaySim has no sequence data (no user order preserved).

# %% imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.append("..")

from backend.pipeline.data_ingestion import PaySimLoader
from backend.pipeline.feature_engineering import FeatureEngineer
from backend.models.isolation_forest import IsolationForestDetector
from backend.models.xgboost_model import XGBoostFraudDetector

sns.set_theme(style="darkgrid")
plt.rcParams.update({"figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
                      "text.color": "#e6edf3", "figure.figsize": (14, 6)})

# %% load paysim dataset
print("Loading PaySim data...")
loader = PaySimLoader("../dataset.csv")
loader.load()
df = loader.df
print(f"Total transactions: {len(df):,}")
print(f"Fraud cases: {df['isFraud'].sum():,} ({df['isFraud'].mean()*100:.2f}%)")
print(f"Transaction types: {df['type'].unique()}")

# %% feature engineering (chunked to avoid memory blowup)
print("\nEngineering features in chunks...")
CHUNK = 500000
engineer = FeatureEngineer()
all_features = []
for start in range(0, len(df), CHUNK):
    chunk = df.iloc[start:start + CHUNK].to_dict("records")
    all_features.append(engineer.paysim_batch_transform(chunk))
    print(f"  Processed {min(start + CHUNK, len(df)):,} / {len(df):,}")
X = pd.concat(all_features, ignore_index=True)
y = df["isFraud"].values.astype(int)
del df, all_features

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")
print(f"Train fraud rate: {y_train.mean()*100:.2f}%")
print(f"Test fraud rate: {y_test.mean()*100:.2f}%")

# %% ISOLATION FOREST
print("\n=== ISOLATION FOREST ===")
if_model = IsolationForestDetector(contamination=y.mean())
if_model.train(X_train.values)
if_preds = if_model.predict(X_test.values)
if_probs = if_model.predict_proba(X_test.values)
if_fpr, if_tpr, _ = roc_curve(y_test, if_probs)
if_auc = auc(if_fpr, if_tpr)

print(classification_report(y_test, if_preds, target_names=["Clean", "Fraud"]))
print(f"AUC-ROC: {if_auc:.4f}")

# %% XGBOOST
print("\n=== XGBOOST ===")
scale = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Scale pos weight: {scale:.1f}")
xgb_model = XGBoostFraudDetector(scale_pos_weight=scale)
xgb_model.train(X_train.values, y_train, X_test.values, y_test)
xgb_preds = xgb_model.predict(X_test.values)
xgb_probs = xgb_model.predict_proba(X_test.values)
xgb_metrics = xgb_model.evaluate(X_test.values, y_test)
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_probs)
xgb_auc = auc(xgb_fpr, xgb_tpr)

print(classification_report(y_test, xgb_preds, target_names=["Clean", "Fraud"]))
for k, v in xgb_metrics.items():
    print(f"{k}: {v:.4f}")

# %% feature importance
importance = xgb_model.get_feature_importance()
fig, ax = plt.subplots()
feats = list(importance.keys())
vals = list(importance.values())
ax.barh(feats, vals, color="#4cc9f0", alpha=0.7)
ax.set_title("XGBoost Feature Importance", color="#e6edf3")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.show()

# %% COMPARISON ROC CURVES
fig, ax = plt.subplots()
ax.plot(if_fpr, if_tpr, label=f"Isolation Forest (AUC = {if_auc:.3f})", color="#4cc9f0", lw=2)
ax.plot(xgb_fpr, xgb_tpr, label=f"XGBoost (AUC = {xgb_auc:.3f})", color="#f72585", lw=2)
ax.plot([0, 1], [0, 1], "k--", alpha=0.3, color="#6e7681")
ax.set_xlabel("False Positive Rate", color="#e6edf3")
ax.set_ylabel("True Positive Rate", color="#e6edf3")
ax.set_title("ROC Curves — PaySim Fraud Detection", color="#e6edf3")
ax.legend()
plt.tight_layout()
plt.show()

# %% SAVE MODELS
if_model.save()
xgb_model.save()
print("\nModels saved to backend/models/artifacts/")
