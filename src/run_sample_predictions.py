"""
VocalNeuro AI - Sample Prediction and End-to-End Verification Script
Runs end-to-end inference on:
1. A training sample
2. A validation sample
3. Multiple held-out unseen test samples (Healthy and Parkinsons)
4. An intentionally degraded/corrupted audio input to verify error handling.

Outputs structured predictions to outputs/predictions/sample_predictions_report.json and .md.
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import get_screening_engine

def run_verification_samples(
    split_manifest_path: str = "data/processed/split_manifest.csv",
    cleaned_dir: str = "data/cleaned",
    output_dir: str = "outputs/predictions"
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    engine = get_screening_engine()
    df_splits = pd.read_csv(split_manifest_path)

    # Pick samples from each split
    train_sample = df_splits[df_splits["split"] == "train"].iloc[0]
    val_sample = df_splits[df_splits["split"] == "validation"].iloc[0]
    test_healthy = df_splits[(df_splits["split"] == "test") & (df_splits["class_label"] == "Healthy")].iloc[0]
    test_parkinsons = df_splits[(df_splits["split"] == "test") & (df_splits["class_label"] == "Parkinsons")].iloc[0]

    samples_to_test = [
        ("Train Set Sample", train_sample),
        ("Validation Set Sample", val_sample),
        ("Unseen Held-out Test Sample (Healthy)", test_healthy),
        ("Unseen Held-out Test Sample (Parkinsons)", test_parkinsons),
    ]

    results = []

    print("=" * 60)
    print("VOCALNEURO AI - END-TO-END SAMPLE PREDICTION VERIFICATION")
    print("=" * 60)

    for desc, row in samples_to_test:
        class_folder = row["class_label"]
        filename = row["filename"]
        audio_path = Path(cleaned_dir) / class_folder / filename

        print(f"\nTesting: {desc}")
        print(f"  File: {filename} | Actual Ground Truth: {row['class_label']} | Split: {row['split']}")

        pred_res = engine.predict_audio(audio_path)

        # Structure record
        rec = {
            "description": desc,
            "filename": filename,
            "split": row["split"],
            "ground_truth": row["class_label"],
            "screening_category": pred_res["category_title"],
            "category_badge": pred_res["category_badge"],
            "model_predicted_class": pred_res["model_prediction"]["raw_class"] if pred_res["model_prediction"] else None,
            "confidence_score": pred_res["model_prediction"]["confidence_score"] if pred_res["model_prediction"] else None,
            "parkinsons_prob": pred_res["model_prediction"]["parkinsons_probability"] if pred_res["model_prediction"] else None,
            "healthy_prob": pred_res["model_prediction"]["healthy_probability"] if pred_res["model_prediction"] else None,
            "acoustic_instability_score": pred_res["acoustic_stability"]["instability_score"] if pred_res["acoustic_stability"] else None,
            "key_biomarkers": {
                "f0_mean": round(pred_res["all_features"]["f0_mean"], 2),
                "jitter_local": round(pred_res["all_features"]["jitter_local"], 3),
                "shimmer_local": round(pred_res["all_features"]["shimmer_local"], 3),
                "hnr": round(pred_res["all_features"]["hnr"], 2)
            } if pred_res.get("all_features") else None
        }
        results.append(rec)

        print(f"  Result Category: {rec['screening_category']}")
        print(f"  Model Prediction: {rec['model_predicted_class']} ({rec['confidence_score']}%)")
        print(f"  Instability Score: {rec['acoustic_instability_score']}/100")
        print(f"  Biomarkers: F0={rec['key_biomarkers']['f0_mean']}Hz, Jitter={rec['key_biomarkers']['jitter_local']}%, Shimmer={rec['key_biomarkers']['shimmer_local']}%, HNR={rec['key_biomarkers']['hnr']}dB")

    # Also test an invalid/silent sample for inconclusive category verification
    print("\nTesting: Invalid Audio Handling (Silent waveform)...")
    silent_audio = np.zeros(8000, dtype=np.float32)
    inconclusive_res = engine.predict_audio(silent_audio.tobytes())
    rec_inconclusive = {
        "description": "Synthetic Silence Test (Audio Quality Check)",
        "filename": "synthetic_silence.wav",
        "split": "N/A",
        "ground_truth": "Invalid/Silent",
        "screening_category": inconclusive_res["category_title"],
        "category_badge": inconclusive_res["category_badge"],
        "status_message": inconclusive_res["status_message"],
        "model_predicted_class": None,
        "confidence_score": None
    }
    results.append(rec_inconclusive)
    print(f"  Result Category: {rec_inconclusive['screening_category']}")
    print(f"  Status: {rec_inconclusive['status_message']}")

    # Save JSON
    json_path = out_path / "sample_predictions_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save Markdown
    md_path = out_path / "sample_predictions_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# VocalNeuro AI — Sample Prediction Verification Report\n\n")
        f.write("| Sample Description | Split | Ground Truth | Screening Category | Model Class (Confidence) | Instability Score |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in results:
            mc = f"{r['model_predicted_class']} ({r['confidence_score']}%)" if r['model_predicted_class'] else "N/A"
            inst = f"{r['acoustic_instability_score']}/100" if r.get('acoustic_instability_score') is not None else "N/A"
            f.write(f"| **{r['description']}** | `{r['split']}` | {r['ground_truth']} | {r['screening_category']} | {mc} | {inst} |\n")

    print(f"\nVerification complete! Reports saved to {json_path} and {md_path}")
    return results

if __name__ == "__main__":
    run_verification_samples()
