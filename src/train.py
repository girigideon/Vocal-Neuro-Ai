"""
VocalNeuro AI - Model Training and Comparison Pipeline
Trains and compares:
1. Random Forest Classifier
2. Support Vector Machine (SVM RBF)
3. XGBoost / Gradient Boosting Classifier
4. Regularized Logistic Regression (Clinical Baseline)

Evaluates with:
- Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, ROC-AUC
- 5-Fold Stratified Cross-Validation on Training Split
- Independent Validation Set Evaluation
- Held-out Test Set Evaluation
- Confusion Matrices and ROC Curve Plots
- Feature Importance / Coefficient Analysis
- Artifact persistence in models/
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RANDOM_SEED = 42

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Calculates comprehensive classification metrics including specificity."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.5

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall_sensitivity": round(rec, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
    }

def train_and_evaluate_models(
    features_csv: str = "data/processed/features.csv",
    models_dir: str = "models",
    outputs_dir: str = "outputs"
) -> Dict[str, Any]:
    models_path = Path(models_dir)
    plots_path = Path(outputs_dir) / "plots"
    reports_path = Path(outputs_dir) / "reports"

    models_path.mkdir(parents=True, exist_ok=True)
    (models_path / "classifiers").mkdir(exist_ok=True)
    (models_path / "preprocessors").mkdir(exist_ok=True)
    (models_path / "metadata").mkdir(exist_ok=True)
    plots_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    df = pd.read_csv(features_csv)
    print(f"Loaded {len(df)} samples from {features_csv}")

    meta_cols = ["filename", "class_label", "label"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    print(f"Number of acoustic features: {len(feature_cols)}")

    X = df[feature_cols].values
    y = df["label"].values

    # Check for NaN / Infs
    if np.isnan(X).any() or np.isinf(X).any():
        print("Imputing non-finite values...")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # 2. Stratified Data Split (70% Train, 15% Validation, 15% Test)
    X_train_val, X_test, y_train_val, y_test, idx_train_val, idx_test = train_test_split(
        X, y, df.index.values, test_size=0.15, random_state=RANDOM_SEED, stratify=y
    )
    val_rel_size = 0.15 / 0.85
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_train_val, y_train_val, idx_train_val, test_size=val_rel_size, random_state=RANDOM_SEED, stratify=y_train_val
    )

    print(f"Dataset Splits: Train={len(y_train)} (H:{sum(y_train==0)}, P:{sum(y_train==1)}), "
          f"Val={len(y_val)} (H:{sum(y_val==0)}, P:{sum(y_val==1)}), "
          f"Test={len(y_test)} (H:{sum(y_test==0)}, P:{sum(y_test==1)})")

    # Save split manifests for complete auditability
    split_df = df[["filename", "class_label", "label"]].copy()
    split_df["split"] = "unknown"
    split_df.loc[idx_train, "split"] = "train"
    split_df.loc[idx_val, "split"] = "validation"
    split_df.loc[idx_test, "split"] = "test"
    split_df.to_csv("data/processed/split_manifest.csv", index=False)

    # 3. Define Candidate Models
    models_config = {
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_split=4,
            min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "SVM_RBF": SVC(
            C=3.0, kernel="rbf", gamma="scale", probability=True, random_state=RANDOM_SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            random_state=RANDOM_SEED
        ),
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=RANDOM_SEED
        )
    }

    # 4. Train, Cross-Validate, and Evaluate Models
    results = {}
    fitted_pipelines = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    for name, clf in models_config.items():
        print(f"\n--- Training and evaluating: {name} ---")
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", clf)
        ])

        # 5-Fold Stratified Cross-Validation on Train
        cv_scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        cv_res = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=cv_scoring)
        cv_summary = {
            "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "cv_recall_mean": round(float(np.mean(cv_res["test_recall"])), 4)
        }
        print(f"  5-Fold CV Accuracy: {cv_summary['cv_accuracy_mean']} ± {cv_summary['cv_accuracy_std']}")

        # Fit on full training set
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        # Evaluate on Validation Set
        y_val_pred = pipeline.predict(X_val)
        y_val_prob = pipeline.predict_proba(X_val)[:, 1]
        val_metrics = compute_metrics(y_val, y_val_pred, y_val_prob)
        print(f"  Validation Acc: {val_metrics['accuracy']}, Recall: {val_metrics['recall_sensitivity']}, F1: {val_metrics['f1_score']}, AUC: {val_metrics['roc_auc']}")

        # Evaluate on Held-out Test Set (Unbiased Final Benchmark)
        y_test_pred = pipeline.predict(X_test)
        y_test_prob = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_test_pred, y_test_prob)
        print(f"  Held-out Test Acc: {test_metrics['accuracy']}, Recall: {test_metrics['recall_sensitivity']}, F1: {test_metrics['f1_score']}, AUC: {test_metrics['roc_auc']}")

        results[name] = {
            "cv_5fold": cv_summary,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "val_predictions": {
                "y_val_true": y_val.tolist(),
                "y_val_pred": y_val_pred.tolist(),
                "y_val_prob": y_val_prob.tolist()
            },
            "test_predictions": {
                "y_test_true": y_test.tolist(),
                "y_test_pred": y_test_pred.tolist(),
                "y_test_prob": y_test_prob.tolist()
            }
        }

    # 5. Select Best Model Based on Validation Performance (Prioritizing F1 & Balanced Accuracy)
    # Never select by test set!
    best_model_name = max(
        results.keys(),
        key=lambda m: (results[m]["validation_metrics"]["f1_score"] + results[m]["validation_metrics"]["accuracy"]) / 2.0
    )
    print(f"\n==========================================")
    print(f"SELECTED FINAL MODEL: {best_model_name}")
    print(f"Validation F1: {results[best_model_name]['validation_metrics']['f1_score']}")
    print(f"Validation Accuracy: {results[best_model_name]['validation_metrics']['accuracy']}")
    print(f"Test Set Accuracy: {results[best_model_name]['test_metrics']['accuracy']}")
    print(f"Test Set F1: {results[best_model_name]['test_metrics']['f1_score']}")
    print(f"==========================================")

    best_pipeline = fitted_pipelines[best_model_name]

    # 6. Save Artifacts Safely
    # Full pipeline
    pipeline_file = models_path / "preprocessors" / "pipeline.joblib"
    joblib.dump(best_pipeline, pipeline_file)

    # Standalone classifier and scaler
    classifier_file = models_path / "classifiers" / "final_classifier.joblib"
    joblib.dump(best_pipeline.named_steps["classifier"], classifier_file)
    scaler_file = models_path / "preprocessors" / "scaler.joblib"
    joblib.dump(best_pipeline.named_steps["scaler"], scaler_file)

    # Feature names and order
    feature_names_file = models_path / "metadata" / "feature_names.json"
    with open(feature_names_file, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    # Complete Metadata & Configuration
    metadata = {
        "model_name": best_model_name,
        "model_version": "1.0.0",
        "training_date": "2026-10-20",
        "random_seed": RANDOM_SEED,
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "classes": ["Healthy", "Parkinsons"],
        "class_mapping": {0: "Healthy", 1: "Parkinsons"},
        "dataset_summary": {
            "total_samples": len(df),
            "train_samples": len(y_train),
            "val_samples": len(y_val),
            "test_samples": len(y_test),
            "healthy_count": int(sum(y == 0)),
            "parkinsons_count": int(sum(y == 1))
        },
        "selected_model_metrics": {
            "validation": results[best_model_name]["validation_metrics"],
            "held_out_test": results[best_model_name]["test_metrics"],
            "cv_5fold": results[best_model_name]["cv_5fold"]
        },
        "all_models_comparison": {
            m: {
                "validation": results[m]["validation_metrics"],
                "test": results[m]["test_metrics"],
                "cv": results[m]["cv_5fold"]
            } for m in results
        },
        "acoustic_stability_thresholds": {
            "jitter_local_max_normal": 1.04,  # Configured research comparison; not clinically validated here.
            "shimmer_local_max_normal": 3.81,  # Configured research comparison; not clinically validated here.
            "hnr_min_normal": 12.0,            # Configured research comparison; not clinically validated here.
            "f0_std_max_normal": 5.0            # Configured research comparison; not clinically validated here.
        }
    }

    metadata_file = models_path / "metadata" / "model_metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 7. Generate Evaluation Plots
    generate_evaluation_plots(results, best_model_name, plots_path)

    # 8. Feature Importance Plot for Tree-based / Linear Model
    generate_feature_importance_plot(best_pipeline, feature_cols, best_model_name, plots_path)

    # 9. Save Comparison Reports (JSON and Markdown)
    save_reports(results, best_model_name, reports_path)

    print(f"\nAll models trained, evaluated, and saved to {models_path}!")
    return metadata

def generate_evaluation_plots(results: Dict[str, Any], best_model_name: str, plots_dir: Path):
    """Generates ROC curves and Confusion Matrices."""
    sns.set_theme(style="whitegrid")

    # 1. ROC Curves
    plt.figure(figsize=(8, 6))
    for name, res in results.items():
        y_test = np.array(res["test_predictions"]["y_test_true"])
        y_prob = np.array(res["test_predictions"]["y_test_prob"])
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = res["test_metrics"]["roc_auc"]
        label = f"{name} (AUC = {auc_val:.3f})"
        if name == best_model_name:
            plt.plot(fpr, tpr, label=f"[Selected] {label}", linewidth=2.5, color="#0d9488")
        else:
            plt.plot(fpr, tpr, label=label, linewidth=1.5, linestyle="--")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.title("ROC Curves Comparison on Held-Out Test Set", fontsize=13, fontweight="bold", pad=12)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curves.png", dpi=200)
    plt.close()

    # 2. Confusion Matrices for All Models
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.5))
    if len(results) == 1:
        axes = [axes]

    for idx, (name, res) in enumerate(results.items()):
        cm = np.array([
            [res["test_metrics"]["confusion_matrix"]["tn"], res["test_metrics"]["confusion_matrix"]["fp"]],
            [res["test_metrics"]["confusion_matrix"]["fn"], res["test_metrics"]["confusion_matrix"]["tp"]]
        ])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues" if name == best_model_name else "Greys",
                    cbar=False, ax=axes[idx],
                    xticklabels=["Healthy", "Parkinsons"],
                    yticklabels=["Healthy", "Parkinsons"])
        title = f"{name}\nAcc: {res['test_metrics']['accuracy']:.1%}"
        if name == best_model_name:
            title = f"[Selected] {title}"
        axes[idx].set_title(title, fontsize=10, fontweight="bold")
        axes[idx].set_xlabel("Predicted Label")
        if idx == 0:
            axes[idx].set_ylabel("True Label")

    plt.suptitle("Confusion Matrices on Held-Out Test Set", fontsize=13, fontweight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close()

def generate_feature_importance_plot(pipeline: Pipeline, feature_names: List[str], model_name: str, plots_dir: Path):
    """Extracts and plots top predictive acoustic biomarkers."""
    clf = pipeline.named_steps["classifier"]
    importances = None

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])

    if importances is not None and len(importances) == len(feature_names):
        top_indices = np.argsort(importances)[::-1][:20]
        top_names = [feature_names[i] for i in top_indices]
        top_vals = [importances[i] for i in top_indices]

        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_vals, y=top_names, palette="viridis", hue=top_names, legend=False)
        plt.title(f"Top 20 Acoustic Biomarkers ({model_name})", fontsize=12, fontweight="bold", pad=12)
        plt.xlabel("Relative Feature Importance / Weight")
        plt.tight_layout()
        plt.savefig(plots_dir / "feature_importances.png", dpi=200)
        plt.close()

def save_reports(results: Dict[str, Any], best_model_name: str, reports_dir: Path):
    """Saves structured comparison metrics JSON and Markdown."""
    # JSON
    comp_json = reports_dir / "model_comparison.json"
    with open(comp_json, "w", encoding="utf-8") as f:
        json.dump({
            "selected_model": best_model_name,
            "models": results
        }, f, indent=2)

    # Markdown
    comp_md = reports_dir / "model_comparison.md"
    with open(comp_md, "w", encoding="utf-8") as f:
        f.write("# VocalNeuro AI — Model Comparison & Evaluation Report\n\n")
        f.write(f"**Selected Final Model:** `{best_model_name}`\n\n")
        f.write("## 1. 5-Fold Stratified Cross-Validation on Training Set\n")
        f.write("| Model | CV Accuracy | CV Recall | CV F1-Score | CV ROC-AUC |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for name, res in results.items():
            cv = res["cv_5fold"]
            star = "★ " if name == best_model_name else ""
            f.write(f"| {star}**{name}** | {cv['cv_accuracy_mean']:.4f} ± {cv['cv_accuracy_std']:.4f} | {cv['cv_recall_mean']:.4f} | {cv['cv_f1_mean']:.4f} | {cv['cv_roc_auc_mean']:.4f} |\n")

        f.write("\n## 2. Validation Set Performance (Selection Set)\n")
        f.write("| Model | Accuracy | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for name, res in results.items():
            vm = res["validation_metrics"]
            star = "★ " if name == best_model_name else ""
            f.write(f"| {star}**{name}** | {vm['accuracy']:.4f} | {vm['recall_sensitivity']:.4f} | {vm['specificity']:.4f} | {vm['f1_score']:.4f} | {vm['roc_auc']:.4f} |\n")

        f.write("\n## 3. Held-Out Test Set Performance (Unbiased Test)\n")
        f.write("| Model | Accuracy | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for name, res in results.items():
            tm = res["test_metrics"]
            star = "★ " if name == best_model_name else ""
            f.write(f"| {star}**{name}** | {tm['accuracy']:.4f} | {tm['recall_sensitivity']:.4f} | {tm['specificity']:.4f} | {tm['f1_score']:.4f} | {tm['roc_auc']:.4f} |\n")

if __name__ == "__main__":
    train_and_evaluate_models()
