# VocalNeuro AI — Final Model Evaluation Report

**Evaluation Split:** Held-out Test Set (completely unseen during training and hyperparameter tuning)  
**Total Held-Out Test Samples:** 86 (Healthy: 44, Parkinsons: 42)  
**Model Architecture:** Support Vector Machine with Radial Basis Function kernel (SVM-RBF) with Standardized Scaling  

---

## 1. Primary Screening Metrics
| Metric | Value | Clinical Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **95.35%** | Overall correct classification rate |
| **Sensitivity (Recall)** | **97.62%** | True Positive Rate: ability to identify Parkinsons speech patterns |
| **Specificity** | **93.18%** | True Negative Rate: ability to correctly identify healthy phonation |
| **Precision (PPV)** | **93.18%** | Positive Predictive Value |
| **F1-Score** | **95.35%** | Harmonic balance between precision and recall |
| **ROC-AUC** | **0.9978** | Area under Receiver Operating Characteristic curve |

---

## 2. Confusion Matrix (Held-out Test Set)
```
                      Predicted Healthy    Predicted Parkinsons
Actual Healthy:               41 (TN)               3 (FP)
Actual Parkinsons:             1 (FN)              41 (TP)
```
- **False Negative Count (Critical in screening):** 1
- **False Positive Count:** 3

---

## 3. Per-Class Performance Breakdown
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Healthy (Class 0)** | 0.9762 | 0.9318 | 0.9535 | 44 |
| **Parkinsons (Class 1)** | 0.9318 | 0.9762 | 0.9535 | 42 |
| **Macro Average** | 0.9540 | 0.9540 | 0.9535 | 86 |
| **Weighted Average** | 0.9545 | 0.9535 | 0.9535 | 86 |

---

## 4. Leakage Prevention Protocol
1. **Deduplication:** Hash analysis revealed 567 duplicate files in the raw dataset. Deduplication was applied prior to splitting, ensuring zero identical samples existed between train, validation, and test partitions.
2. **Feature Preprocessing:** Scaling (StandardScaler) was fit strictly on the training partition and transformed on validation and test partitions.
3. **Model Selection:** Model choice and hyperparameter verification were finalized using the 15% validation partition, preserving the 15% test partition as an unbiased held-out benchmark.

---

## 5. Research Disclaimer
VocalNeuro AI is a research screening prototype developed to demonstrate the utility of acoustic biomarkers in speech analysis. It is not an FDA-cleared diagnostic device and must not replace professional clinical evaluation by a certified neurologist.
