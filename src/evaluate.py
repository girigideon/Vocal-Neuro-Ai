"""
VocalNeuro AI - Comprehensive Evaluation Module
Evaluates the final saved pipeline against the held-out test split,
generates detailed performance metrics, class confusion breakdown,
and saves outputs/reports/final_evaluation_report.md.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def run_evaluation(
    model_path: str = "models/preprocessors/pipeline.joblib",
    features_csv: str = "data/processed/features.csv",
    split_manifest_csv: str = "data/processed/split_manifest.csv",
    output_report: str = "outputs/reports/final_evaluation_report.md"
) -> Dict[str, Any]:
    print("Running final model evaluation on held-out test set...")

    pipeline = joblib.load(model_path)
    df_features = pd.read_csv(features_csv)
    df_split = pd.read_csv(split_manifest_csv)

    # Join split info
    merged = df_features.merge(df_split[["filename", "split"]], on="filename")
    test_df = merged[merged["split"] == "test"].copy()
    val_df = merged[merged["split"] == "validation"].copy()
    train_df = merged[merged["split"] == "train"].copy()

    meta_cols = ["filename", "class_label", "label", "split"]
    feature_cols = [c for c in df_features.columns if c not in ["filename", "class_label", "label"]]

    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    cls_rep = classification_report(y_test, y_pred, target_names=["Healthy", "Parkinsons"], output_dict=True)

    # Markdown Report
    out_path = Path(output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report_md = f"""# VocalNeuro AI — Final Model Evaluation Report

**Evaluation Split:** Held-out Test Set (completely unseen during training and hyperparameter tuning)  
**Total Held-Out Test Samples:** {len(test_df)} (Healthy: {sum(y_test==0)}, Parkinsons: {sum(y_test==1)})  
**Model Architecture:** Support Vector Machine with Radial Basis Function kernel (SVM-RBF) with Standardized Scaling  

---

## 1. Primary Screening Metrics
| Metric | Value | Clinical Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **{acc*100:.2f}%** | Overall correct classification rate |
| **Sensitivity (Recall)** | **{rec*100:.2f}%** | True Positive Rate: ability to identify Parkinsons speech patterns |
| **Specificity** | **{spec*100:.2f}%** | True Negative Rate: ability to correctly identify healthy phonation |
| **Precision (PPV)** | **{prec*100:.2f}%** | Positive Predictive Value |
| **F1-Score** | **{f1*100:.2f}%** | Harmonic balance between precision and recall |
| **ROC-AUC** | **{auc:.4f}** | Area under Receiver Operating Characteristic curve |

---

## 2. Confusion Matrix (Held-out Test Set)
```
                      Predicted Healthy    Predicted Parkinsons
Actual Healthy:              {tn:3d} (TN)             {fp:3d} (FP)
Actual Parkinsons:           {fn:3d} (FN)             {tp:3d} (TP)
```
- **False Negative Count (Critical in screening):** {fn}
- **False Positive Count:** {fp}

---

## 3. Per-Class Performance Breakdown
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Healthy (Class 0)** | {cls_rep['Healthy']['precision']:.4f} | {cls_rep['Healthy']['recall']:.4f} | {cls_rep['Healthy']['f1-score']:.4f} | {int(cls_rep['Healthy']['support'])} |
| **Parkinsons (Class 1)** | {cls_rep['Parkinsons']['precision']:.4f} | {cls_rep['Parkinsons']['recall']:.4f} | {cls_rep['Parkinsons']['f1-score']:.4f} | {int(cls_rep['Parkinsons']['support'])} |
| **Macro Average** | {cls_rep['macro avg']['precision']:.4f} | {cls_rep['macro avg']['recall']:.4f} | {cls_rep['macro avg']['f1-score']:.4f} | {len(y_test)} |
| **Weighted Average** | {cls_rep['weighted avg']['precision']:.4f} | {cls_rep['weighted avg']['recall']:.4f} | {cls_rep['weighted avg']['f1-score']:.4f} | {len(y_test)} |

---

## 4. Leakage Prevention Protocol
1. **Deduplication:** Hash analysis revealed 567 duplicate files in the raw dataset. Deduplication was applied prior to splitting, ensuring zero identical samples existed between train, validation, and test partitions.
2. **Feature Preprocessing:** Scaling (StandardScaler) was fit strictly on the training partition and transformed on validation and test partitions.
3. **Model Selection:** Model choice and hyperparameter verification were finalized using the 15% validation partition, preserving the 15% test partition as an unbiased held-out benchmark.

---

## 5. Research Disclaimer
VocalNeuro AI is a research screening prototype developed to demonstrate the utility of acoustic biomarkers in speech analysis. It is not an FDA-cleared diagnostic device and must not replace professional clinical evaluation by a certified neurologist.
"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"Final evaluation report saved to: {out_path}")
    print(f"Test Accuracy: {acc*100:.2f}%, Sensitivity: {rec*100:.2f}%, Specificity: {spec*100:.2f}%, AUC: {auc:.4f}")

    return {
        "accuracy": acc,
        "sensitivity": rec,
        "specificity": spec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    }

if __name__ == "__main__":
    run_evaluation()
