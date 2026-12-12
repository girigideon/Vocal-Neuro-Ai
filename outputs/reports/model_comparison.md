# VocalNeuro AI — Model Comparison & Evaluation Report

**Selected Final Model:** `SVM_RBF`

## 1. 5-Fold Stratified Cross-Validation on Training Set
| Model | CV Accuracy | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :--- | :--- | :--- | :--- |
| **RandomForest** | 0.9191 ± 0.0262 | 0.8981 | 0.9173 | 0.9804 |
| ★ **SVM_RBF** | 0.9141 ± 0.0388 | 0.9235 | 0.9152 | 0.9795 |
| **XGBoost** | 0.9418 ± 0.0327 | 0.9336 | 0.9414 | 0.9837 |
| **LogisticRegression** | 0.8459 ± 0.0325 | 0.8265 | 0.8421 | 0.8719 |

## 2. Validation Set Performance (Selection Set)
| Model | Accuracy | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RandomForest** | 0.9059 | 0.8095 | 1.0000 | 0.8947 | 0.9834 |
| ★ **SVM_RBF** | 0.9059 | 0.8571 | 0.9535 | 0.9000 | 0.9834 |
| **XGBoost** | 0.8941 | 0.7857 | 1.0000 | 0.8800 | 0.9961 |
| **LogisticRegression** | 0.8824 | 0.8095 | 0.9535 | 0.8718 | 0.9324 |

## 3. Held-Out Test Set Performance (Unbiased Test)
| Model | Accuracy | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RandomForest** | 0.9651 | 0.9524 | 0.9773 | 0.9639 | 0.9946 |
| ★ **SVM_RBF** | 0.9535 | 0.9762 | 0.9318 | 0.9535 | 0.9978 |
| **XGBoost** | 0.9302 | 0.9286 | 0.9318 | 0.9286 | 0.9935 |
| **LogisticRegression** | 0.8372 | 0.8333 | 0.8409 | 0.8333 | 0.9508 |
