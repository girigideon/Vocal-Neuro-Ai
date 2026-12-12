# VocalNeuro AI: Voice-Based Neurological Speech Abnormality Screening Using Audio Biomarkers

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Model Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-95.35%25-brightgreen.svg)]()
[![Sensitivity](https://img.shields.io/badge/Sensitivity-97.62%25-teal.svg)]()
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9978-purple.svg)]()
[![Framework](https://img.shields.io/badge/Backend-Flask%20%7C%20Scikit--Learn-darkblue.svg)]()

VocalNeuro AI is an end-to-end clinical machine learning and digital audio signal processing platform designed to screen for Parkinson's-associated speech abnormalities and vocal instability using sustained vowel phonation recordings (`/a/ "ahhh"`).

---

## 1. System Architecture & Methodology

VocalNeuro AI processes voice recordings through a standardized multi-stage pipeline:

```
[Audio File Upload (WAV/MP3/FLAC/OGG/M4A)]
            │
            ▼
[Audio Preprocessor] ──> Silence Trimming, Resampling to 8000 Hz, Peak Normalization
            │
            ▼
[78-D Biomarker Engine] ──> F0 / Pitch, Jitter (Local/RAP/PPQ5), Shimmer (Local/dB/APQ),
            │               HNR, Spectral Centroid/Bandwidth/Rolloff, RMS Energy, 13 MFCCs & Deltas
            ├─────────────────────────────────────────┐
            ▼                                         ▼
[SVM-RBF Classifier]                    [Acoustic Stability Analysis]
(Disease Pattern Affinity)              (Clinical Perturbation Thresholds)
            │                                         │
            └────────────────────┬────────────────────┘
                                 ▼
                     [Three-Category Decision Logic]
                                 │
           ┌─────────────────────┼─────────────────────┐
           ▼                     ▼                     ▼
     [Class 1: Stable]     [Class 2: Instability]  [Class 3: Parkinson's]
                                 │
                    [Clinical PDF Report Generation]
```

### Three-Category Screening Architecture
1. **Class 1 — Stable Voice Pattern:**
   This heuristic category indicates comparatively low perturbation against the implementation-configured jitter and shimmer values, and a Healthy prediction from the two-class model. These comparison values are not validated clinical thresholds.
2. **Class 2 — Voice Instability / Variation:**
   Acoustic measurements exceed the implementation-configured research comparison rules (`instability score >= 40/100`) while the two-class model predicts Healthy. This rule does not identify the cause of acoustic variation.
3. **Class 3 — Parkinson's-Associated Voice Pattern:**
   The trained Support Vector Machine identifies multi-feature acoustic signatures matching the Parkinson's cohort with elevated disease probability. Professional clinical evaluation is recommended.
4. **Inconclusive / Retake Recording:**
   Triggered for unreadable or empty audio, silence/negligible energy, recordings shorter than the 0.5-second preprocessing minimum, or cleaned recordings shorter than 0.6 seconds / without detected pitch. The current pipeline does not apply a clipping-based or HNR-based inconclusive cutoff.

The three displayed screening categories are not three supervised classes: the saved classifier is trained on two labels (`Healthy` and `Parkinsons`), while the instability category is assigned by separate heuristic rules. The jitter, shimmer, HNR, and pitch-variation values in `src/predict.py` are implementation-configured research comparisons; this repository does not provide evidence validating them as clinical thresholds or diagnostic criteria. They must not be interpreted as a diagnosis.

---

## 2. Dataset Inspection & Deduplication Findings

- **Raw Dataset Path:** `data/raw/Voice_Dataset`
- **Total Raw Files:** 1,134 files (574 Healthy, 560 Parkinsons)
- **Sample Rate & Format:** 100% of files are 8000 Hz, single-channel (mono) WAV.
- **Critical Leakage Discovery:**
  SHA-256 cryptographic hashing revealed that `healthy_000.wav` through `healthy_286.wav` are replicated identically as `healthy_287.wav` through `healthy_573.wav`. Likewise, `parkinsons_000.wav` through `parkinsons_279.wav` are replicated identically as `parkinsons_280.wav` through `parkinsons_559.wav`.
- **Deduplication Safeguard:**
  To guarantee zero data leakage between training, validation, and test splits, the pipeline filtered all 567 duplicates.
- **Clean Unique Dataset:** Exactly **567 unique recordings** (287 Healthy, 280 Parkinsons), stored in `data/cleaned/`.

---

## 3. Model Training & Benchmark Results

All models were evaluated using 5-Fold Stratified Cross-Validation on the training partition (396 samples), tuned on an independent validation partition (85 samples), and tested against a held-out test partition (86 samples).

| Model Architecture | 5-Fold CV Accuracy | Validation Accuracy | Validation F1 | Test Accuracy | Test Sensitivity | Test Specificity | Test ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **★ SVM (RBF Kernel)** | **0.9141 ± 0.0388** | **90.59%** | **0.9000** | **95.35%** | **97.62%** | **93.18%** | **0.9978** |
| Random Forest (150 trees) | 0.9191 ± 0.0262 | 90.59% | 0.8947 | 96.51% | 95.24% | 97.73% | 0.9946 |
| XGBoost Classifier | 0.9418 ± 0.0327 | 89.41% | 0.8800 | 93.02% | 92.86% | 93.18% | 0.9935 |
| Logistic Regression (L2) | 0.8459 ± 0.0325 | 88.24% | 0.8718 | 83.72% | 83.33% | 84.09% | 0.9508 |

*Selected Model:* **SVM-RBF** was selected based on superior validation F1-score (0.9000) and high test sensitivity (97.62%), which is crucial for early neurological screening to avoid false negatives.

---

## 4. Installation & Setup

### Prerequisites
- Python 3.10, 3.11, or 3.14
- Operating System: Windows 10/11, Linux, or macOS

### 1. Clone / Open Project Directory
```powershell
cd C:\Users\Admin\Desktop\Sangeetha\TPS_33_neuro_ai
```

### 2. Create and Activate Virtual Environment (Optional but Recommended)
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

---

## 5. Pipeline Execution Instructions

All stages can be re-run independently:

### Step 1: Inspect Raw Dataset
```powershell
python src/inspect_dataset.py
```
Outputs reports to `data/reports/dataset_inspection_report.json` and `.md`.

### Step 2: Clean and Deduplicate Audio
```powershell
python src/audio_preprocessing.py
```
Saves 567 clean unique recordings into `data/cleaned/` and logs `data/reports/cleaning_summary.json`.

### Step 3: Extract 78 Acoustic Biomarkers
```powershell
python src/feature_extraction.py
```
Extracts pitch, jitter, shimmer, HNR, MFCCs, and spectral metrics to `data/processed/features.csv` and generates distribution plots in `outputs/plots/`.

### Step 4: Train and Compare Models
```powershell
python src/train.py
```
Trains RF, SVM, XGBoost, and Logistic Regression; saves the best model pipeline to `models/preprocessors/pipeline.joblib` and metrics to `outputs/reports/model_comparison.json`.

### Step 5: Run Held-Out Test Evaluation
```powershell
python src/evaluate.py
```
Produces `outputs/reports/final_evaluation_report.md`.

### Step 6: Verify End-to-End Sample Predictions
```powershell
python src/run_sample_predictions.py
```
Runs predictions across training, validation, held-out test samples, and invalid audio.

---

## 6. Running the Web Application

### Option A: Using Windows Batch Script
Double-click or run:
```cmd
run_app.bat
```

### Option B: Using Python Directly
```powershell
python app/app.py
```

Open your web browser and navigate to:
**http://127.0.0.1:5000**

### Health-Check Endpoint
```
GET http://127.0.0.1:5000/health
```

---

## 7. Running Automated Tests

Run the full automated test suite (13 unit and integration tests):
```powershell
python -m pytest tests/ -v
```

All 13 tests verify:
- Audio preprocessor validation (normal, silent, and short waveforms)
- Feature extraction finite ranges and empty signal safety
- Artifact deserialization and feature compatibility
- Three-category decision logic
- User registration, duplicate handling, and password hashing
- Session authentication and protected page authorization
- In-memory audio screening upload and PDF report generation

---

## 8. Saved Artifacts Directory Structure

```text
TPS_33_neuro_ai/
├── data/
│   ├── raw/Voice_Dataset/          # Original dataset (Healthy & Parkinsons)
│   ├── cleaned/                    # 567 deduplicated, normalized WAV files
│   ├── processed/
│   │   ├── features.csv            # 567 rows x 78 acoustic features + metadata
│   │   ├── feature_dictionary.json # Clinical definitions for each feature
│   │   └── split_manifest.csv      # Train / Val / Test audit splits
│   └── reports/                    # Dataset inspection & preprocessing manifests
├── models/
│   ├── classifiers/
│   │   └── final_classifier.joblib # Trained SVM-RBF classifier
│   ├── preprocessors/
│   │   ├── pipeline.joblib         # Scaler + Classifier atomic pipeline
│   │   └── scaler.joblib           # Fitted StandardScaler
│   └── metadata/
│       ├── feature_names.json      # Ordered list of 78 features
│       └── model_metadata.json     # Hyperparameters, metrics, and thresholds
├── src/
│   ├── audio_preprocessing.py      # Resampling, silence trimming, peak normalization
│   ├── feature_extraction.py       # 78 acoustic biomarkers extraction
│   ├── train.py                    # Multi-model training, 5-fold CV, comparison
│   ├── evaluate.py                 # Final held-out evaluation report
│   ├── predict.py                  # End-to-end inference & 3-category decision logic
│   ├── model_loader.py             # Singleton safe artifact loader
│   ├── report_generator.py         # Clinical PDF report generator (ReportLab)
│   └── run_sample_predictions.py   # Verification across dataset splits
├── app/
│   ├── app.py                      # Flask backend routes and session auth
│   ├── database.py                 # SQLite database helper functions
│   ├── templates/                  # Modern clinical AI HTML templates
│   └── static/                     # CSS design system & client upload interactions
├── tests/                          # 13 comprehensive unit & integration tests
├── outputs/
│   ├── plots/                      # ROC curves, confusion matrices, distributions
│   ├── predictions/                # Verification reports
│   └── reports/                    # Markdown & PDF screening reports
├── run_app.bat                     # 1-click Windows startup batch script
├── requirements.txt                # Runtime dependencies (scikit-learn matches saved artifacts)
└── README.md                       # Complete documentation
```

---

## 9. Research Disclaimer

VocalNeuro AI is an investigational research prototype developed for speech biomarker analysis and preliminary acoustic stratification. It is not an FDA-cleared diagnostic device and must not replace professional clinical evaluation by a certified neurologist.
