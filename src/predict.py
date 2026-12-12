"""
VocalNeuro AI - Clinical Screening & Prediction Engine
Integrates:
1. Audio quality validation & preprocessing
2. 78-dimensional Acoustic Biomarker extraction
3. ML inference via trained pipeline
4. Documented Acoustic Stability Analysis module
5. Three-category screening assignment + Inconclusive handling
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import logging
from typing import Dict, Any, Union, Optional, Tuple

import numpy as np
import pandas as pd

from src.audio_preprocessing import AudioPreprocessor
from src.feature_extraction import AudioFeatureExtractor, FEATURE_DICTIONARY
from src.model_loader import ModelManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Heuristic comparison values; this project does not establish their clinical validity.
NORMATIVE_THRESHOLDS = {
    "jitter_local_max": 1.04,     # % (Cycle-to-cycle pitch perturbation norm)
    "shimmer_local_max": 3.81,    # % (Cycle-to-cycle amplitude perturbation norm)
    "hnr_min": 12.0,              # dB (Harmonics-to-noise ratio norm for sustained /a/)
    "f0_std_max": 5.0             # Hz (Frequency tremor / pitch standard deviation norm)
}

class ScreeningEngine:
    """
    End-to-end voice screening engine for VocalNeuro AI.
    """
    def __init__(self, base_dir: Optional[Path] = None):
        self.model_manager = ModelManager.get_instance(base_dir=base_dir)
        self.pipeline, self.feature_names, self.metadata = self.model_manager.load_artifacts()
        self.preprocessor = AudioPreprocessor()
        self.extractor = AudioFeatureExtractor()

    def analyze_acoustic_stability(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Evaluates vocal fold vibration regularity and stability independent of the ML classifier.
        Compares perturbation measurements with configured research thresholds.
        """
        jitter = features.get("jitter_local", 0.0)
        shimmer = features.get("shimmer_local", 0.0)
        hnr = features.get("hnr", 0.0)
        f0_std = features.get("f0_std", 0.0)

        jitter_flag = jitter > NORMATIVE_THRESHOLDS["jitter_local_max"]
        shimmer_flag = shimmer > NORMATIVE_THRESHOLDS["shimmer_local_max"]
        hnr_flag = hnr < NORMATIVE_THRESHOLDS["hnr_min"]
        f0_std_flag = f0_std > NORMATIVE_THRESHOLDS["f0_std_max"]

        flags = [jitter_flag, shimmer_flag, hnr_flag, f0_std_flag]
        flagged_count = sum(flags)

        # Quantitative Instability Score (0 to 100)
        # Jitter contribution (up to 30)
        j_contrib = min(30.0, (jitter / NORMATIVE_THRESHOLDS["jitter_local_max"]) * 15.0)
        # Shimmer contribution (up to 30)
        s_contrib = min(30.0, (shimmer / NORMATIVE_THRESHOLDS["shimmer_local_max"]) * 15.0)
        # HNR penalty (up to 25)
        hnr_diff = max(0.0, NORMATIVE_THRESHOLDS["hnr_min"] - hnr)
        h_contrib = min(25.0, (hnr_diff / 12.0) * 25.0)
        # F0 stability penalty (up to 15)
        f_contrib = min(15.0, (f0_std / NORMATIVE_THRESHOLDS["f0_std_max"]) * 7.5)

        instability_score = round(float(j_contrib + s_contrib + h_contrib + f_contrib), 1)
        instability_score = min(100.0, max(0.0, instability_score))

        has_elevated_instability = (flagged_count >= 2) or (instability_score >= 40.0)

        biomarker_breakdown = {
            "jitter_local": {
                "value": round(jitter, 3),
                "threshold": NORMATIVE_THRESHOLDS["jitter_local_max"],
                "unit": "%",
                "status": "Above configured comparison" if jitter_flag else "Within configured comparison"
            },
            "shimmer_local": {
                "value": round(shimmer, 3),
                "threshold": NORMATIVE_THRESHOLDS["shimmer_local_max"],
                "unit": "%",
                "status": "Above configured comparison" if shimmer_flag else "Within configured comparison"
            },
            "hnr": {
                "value": round(hnr, 2),
                "threshold": NORMATIVE_THRESHOLDS["hnr_min"],
                "unit": "dB",
                "status": "Below configured comparison" if hnr_flag else "Within configured comparison"
            },
            "f0_std": {
                "value": round(f0_std, 2),
                "threshold": NORMATIVE_THRESHOLDS["f0_std_max"],
                "unit": "Hz",
                "status": "Above configured comparison" if f0_std_flag else "Within configured comparison"
            }
        }

        return {
            "instability_score": instability_score,
            "has_elevated_instability": has_elevated_instability,
            "flagged_biomarkers_count": flagged_count,
            "biomarker_breakdown": biomarker_breakdown
        }

    def predict_audio(self, audio_source: Union[str, Path, bytes, Any]) -> Dict[str, Any]:
        """
        Runs the full screening pipeline on an audio input.
        Returns complete structured results including category, confidence, and features.
        """
        # 1. Audio Preprocessing & Quality Check
        audio_y, sr, audio_meta = self.preprocessor.load_and_validate(audio_source)

        if not audio_meta["is_valid"]:
            return {
                "success": False,
                "category_id": 0,
                "category_title": "Inconclusive / Retake Recording",
                "category_badge": "inconclusive",
                "status_message": audio_meta.get("error", "Audio quality inadequate for diagnostic screening."),
                "audio_quality": {
                    "is_acceptable": False,
                    "duration_seconds": audio_meta.get("original_duration", 0.0),
                    "clean_duration_seconds": audio_meta.get("clean_duration", 0.0),
                    "rms_energy": audio_meta.get("rms_energy", 0.0),
                    "reason": audio_meta.get("error")
                },
                "model_prediction": None,
                "acoustic_stability": None,
                "extracted_biomarkers": None,
                "disclaimer": self._get_disclaimer()
            }

        # 2. Extract Acoustic Features
        features = self.extractor.extract_features(audio_y, sr)

        # Additional audio quality check based on signal acoustic properties
        if features.get("f0_mean", 0.0) == 0.0 or audio_meta.get("clean_duration", 0.0) < 0.6:
            return {
                "success": False,
                "category_id": 0,
                "category_title": "Inconclusive / Retake Recording",
                "category_badge": "inconclusive",
                "status_message": "Insufficient vocal fold periodicity detected. Please sustain a steady vowel 'ahhh' clearly into the microphone.",
                "audio_quality": {
                    "is_acceptable": False,
                    "duration_seconds": audio_meta.get("clean_duration", 0.0),
                    "reason": "No steady phonation detected"
                },
                "model_prediction": None,
                "acoustic_stability": None,
                "extracted_biomarkers": features,
                "disclaimer": self._get_disclaimer()
            }

        # 3. Model Inference
        # Build feature vector strictly matching feature_names order
        feature_vector = np.array([features[name] for name in self.feature_names], dtype=np.float32).reshape(1, -1)

        raw_pred = int(self.pipeline.predict(feature_vector)[0])
        probabilities = self.pipeline.predict_proba(feature_vector)[0]
        prob_healthy = float(probabilities[0])
        prob_parkinsons = float(probabilities[1])

        # 4. Independent Acoustic Stability Analysis
        stability_res = self.analyze_acoustic_stability(features)

        # 5. Three-Class Screening Assignment Logic
        if raw_pred == 1 or prob_parkinsons >= 0.50:
            category_id = 3
            category_title = "Class 3 — Parkinson's-Associated Voice Pattern"
            category_badge = "parkinsons"
            summary_statement = (
                "The trained machine learning model detected acoustic biomarker signatures "
                "resembling speech patterns found in Parkinson's disease recordings in our validation cohort. "
                "Consultation with a speech-language pathologist or neurologist is recommended for clinical correlation."
            )
        elif stability_res["has_elevated_instability"]:
            category_id = 2
            category_title = "Class 2 — Voice Instability / Variation"
            category_badge = "instability"
            summary_statement = (
                "Acoustic analysis exceeded configured research comparison values for fundamental-frequency or amplitude "
                "variation, while the two-class model predicted Healthy. These values are not validated clinical thresholds, "
                "and this result does not identify a cause for the variation."
            )
        else:
            category_id = 1
            category_title = "Class 1 — Stable Voice Pattern"
            category_badge = "stable"
            summary_statement = (
                "The measured voice pattern showed lower perturbation relative to configured research comparison values, "
                "and the two-class model predicted Healthy. These values are not validated clinical thresholds, and this is not a diagnosis."
            )

        # Top predictive biomarker summary for user explanation
        top_biomarkers_summary = [
            {
                "name": "Fundamental Frequency (Pitch)",
                "key": "f0_mean",
                "value": f"{features['f0_mean']:.1f} Hz (±{features['f0_std']:.1f} Hz)",
                "description": "Average voice pitch and frequency stability over phonation."
            },
            {
                "name": "Pitch Perturbation (Jitter)",
                "key": "jitter_local",
                "value": f"{features['jitter_local']:.3f}%",
                "norm_reference": "< 1.04%",
                "status": stability_res["biomarker_breakdown"]["jitter_local"]["status"],
                "description": "Cycle-to-cycle frequency variation."
            },
            {
                "name": "Amplitude Perturbation (Shimmer)",
                "key": "shimmer_local",
                "value": f"{features['shimmer_local']:.3f}%",
                "norm_reference": "< 3.81%",
                "status": stability_res["biomarker_breakdown"]["shimmer_local"]["status"],
                "description": "Cycle-to-cycle amplitude / loudness variation."
            },
            {
                "name": "Harmonics-to-Noise Ratio (HNR)",
                "key": "hnr",
                "value": f"{features['hnr']:.2f} dB",
                "norm_reference": "> 12.0 dB",
                "status": stability_res["biomarker_breakdown"]["hnr"]["status"],
                "description": "Ratio of periodic vocal fold harmonics to glottal turbulence noise."
            },
            {
                "name": "Spectral Centroid",
                "key": "spectral_centroid_mean",
                "value": f"{features['spectral_centroid_mean']:.1f} Hz",
                "description": "Acoustic center of mass representing vocal brightness."
            },
            {
                "name": "Primary Cepstral Biomarker (MFCC 1)",
                "key": "mfcc_1_mean",
                "value": f"{features['mfcc_1_mean']:.2f}",
                "description": "Vocal tract filter envelope representation."
            }
        ]

        return {
            "success": True,
            "category_id": category_id,
            "category_title": category_title,
            "category_badge": category_badge,
            "summary_statement": summary_statement,
            "model_prediction": {
                "raw_class": "Parkinsons" if raw_pred == 1 else "Healthy",
                "raw_label": raw_pred,
                "confidence_score": round(float(prob_parkinsons if raw_pred == 1 else prob_healthy) * 100.0, 1),
                "parkinsons_probability": round(prob_parkinsons * 100.0, 1),
                "healthy_probability": round(prob_healthy * 100.0, 1),
                "model_name": self.metadata.get("model_name", "SVM_RBF"),
                "model_version": self.metadata.get("model_version", "1.0.0")
            },
            "acoustic_stability": stability_res,
            "top_biomarkers": top_biomarkers_summary,
            "all_features": features,
            "audio_quality": {
                "is_acceptable": True,
                "duration_seconds": audio_meta.get("clean_duration", 0.0),
                "sample_rate_hz": sr,
                "rms_energy": round(audio_meta.get("rms_energy", 0.0), 4),
                "peak_amplitude": round(audio_meta.get("peak_after", 0.0), 3)
            },
            "disclaimer": self._get_disclaimer()
        }

    def _get_disclaimer(self) -> str:
        return (
            "VocalNeuro AI is an investigational research screening prototype for speech biomarker analysis. "
            "It does not provide a medical diagnosis of Parkinson's disease or other neurological disorders. "
            "Screening results must be interpreted only in conjunction with formal clinical evaluation by a licensed healthcare professional."
        )

# Global engine instance
_engine_instance: Optional[ScreeningEngine] = None

def get_screening_engine() -> ScreeningEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = ScreeningEngine()
    return _engine_instance

def predict_single_file(filepath: Union[str, Path]) -> Dict[str, Any]:
    engine = get_screening_engine()
    return engine.predict_audio(filepath)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
    else:
        test_file = "data/cleaned/Healthy/healthy_000.wav"

    print(f"Testing prediction on: {test_file}")
    res = predict_single_file(test_file)
    print(f"Result Category: {res['category_title']}")
    if res['model_prediction']:
        print(f"Model Class: {res['model_prediction']['raw_class']} ({res['model_prediction']['confidence_score']}% confidence)")
        print(f"Acoustic Stability Score: {res['acoustic_stability']['instability_score']}/100")
