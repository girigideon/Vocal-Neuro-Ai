"""
VocalNeuro AI - Acoustic Feature Extraction Engine
Extracts audio features for research screening:
- Fundamental Frequency (F0) & Pitch Stability
- Jitter (local, RAP, PPQ5)
- Shimmer (local, dB, APQ3, APQ5)
- Harmonics-to-Noise Ratio (HNR)
- Spectral Centroid, Bandwidth, Rolloff, Flatness, Zero Crossing Rate
- RMS Energy & Energy Entropy
- MFCCs (1-13 mean & std) and Delta-MFCCs (1-13 mean & std)
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DICTIONARY: Dict[str, Dict[str, str]] = {
    "f0_mean": {
        "category": "Fundamental Frequency (Pitch)",
        "unit": "Hz",
        "description": "Average fundamental vocal fold vibration frequency during phonation."
    },
    "f0_std": {
        "category": "Fundamental Frequency (Pitch)",
        "unit": "Hz",
        "description": "Standard deviation of pitch across voiced frames; reflects frequency tremor and instability."
    },
    "f0_min": {
        "category": "Fundamental Frequency (Pitch)",
        "unit": "Hz",
        "description": "Lowest detected fundamental frequency."
    },
    "f0_max": {
        "category": "Fundamental Frequency (Pitch)",
        "unit": "Hz",
        "description": "Highest detected fundamental frequency."
    },
    "f0_range": {
        "category": "Fundamental Frequency (Pitch)",
        "unit": "Hz",
        "description": "Pitch range (f0_max - f0_min) over the sustained phonation."
    },
    "jitter_local": {
        "category": "Pitch Perturbation (Jitter)",
        "unit": "%",
        "description": "Cycle-to-cycle relative perturbation of fundamental frequency periods."
    },
    "jitter_rap": {
        "category": "Pitch Perturbation (Jitter)",
        "unit": "%",
        "description": "Relative Average Perturbation; 3-point cycle-to-cycle period perturbation quotient."
    },
    "jitter_ppq5": {
        "category": "Pitch Perturbation (Jitter)",
        "unit": "%",
        "description": "Five-point Period Perturbation Quotient; period variation evaluated across 5 consecutive cycles."
    },
    "shimmer_local": {
        "category": "Amplitude Perturbation (Shimmer)",
        "unit": "%",
        "description": "Cycle-to-cycle relative perturbation of peak acoustic pressure amplitudes."
    },
    "shimmer_db": {
        "category": "Amplitude Perturbation (Shimmer)",
        "unit": "dB",
        "description": "Cycle-to-cycle amplitude perturbation measured in decibels."
    },
    "shimmer_apq3": {
        "category": "Amplitude Perturbation (Shimmer)",
        "unit": "%",
        "description": "Three-point Amplitude Perturbation Quotient."
    },
    "shimmer_apq5": {
        "category": "Amplitude Perturbation (Shimmer)",
        "unit": "%",
        "description": "Five-point Amplitude Perturbation Quotient."
    },
    "hnr": {
        "category": "Harmonics & Glottal Noise",
        "unit": "dB",
        "description": "Harmonics-to-Noise Ratio; proportion of periodic vocal fold harmonics to turbulent aspiration noise."
    },
    "spectral_centroid_mean": {
        "category": "Spectral Properties",
        "unit": "Hz",
        "description": "Average center of mass of the audio power spectrum; corresponds to perceived vocal brightness/sharpness."
    },
    "spectral_centroid_std": {
        "category": "Spectral Properties",
        "unit": "Hz",
        "description": "Variability of spectral center of mass over time."
    },
    "spectral_bandwidth_mean": {
        "category": "Spectral Properties",
        "unit": "Hz",
        "description": "Average spectral spread around the centroid."
    },
    "spectral_bandwidth_std": {
        "category": "Spectral Properties",
        "unit": "Hz",
        "description": "Variability of spectral bandwidth."
    },
    "spectral_rolloff_mean": {
        "category": "Spectral Properties",
        "unit": "Hz",
        "description": "Frequency below which 85% of total spectral power is concentrated."
    },
    "spectral_rolloff_std": {
        "category": "Spectral Properties",
        "unit": "Hz",
        "description": "Variability of 85% spectral rolloff frequency."
    },
    "spectral_flatness_mean": {
        "category": "Spectral Properties",
        "unit": "ratio [0-1]",
        "description": "Mean spectral flatness (Wiener entropy); ratio of geometric mean to arithmetic mean of spectrum."
    },
    "spectral_flatness_std": {
        "category": "Spectral Properties",
        "unit": "ratio [0-1]",
        "description": "Variability of spectral flatness."
    },
    "zero_crossing_rate_mean": {
        "category": "Spectral Properties",
        "unit": "rate",
        "description": "Mean rate of signal sign-changes per frame; reflects high-frequency noisiness."
    },
    "zero_crossing_rate_std": {
        "category": "Spectral Properties",
        "unit": "rate",
        "description": "Standard deviation of zero-crossing rate."
    },
    "rms_energy_mean": {
        "category": "Energy & Intensity",
        "unit": "amplitude",
        "description": "Mean root-mean-square energy level across frames."
    },
    "rms_energy_std": {
        "category": "Energy & Intensity",
        "unit": "amplitude",
        "description": "Temporal variation and dynamics in acoustic energy."
    },
    "energy_entropy": {
        "category": "Energy & Intensity",
        "unit": "entropy",
        "description": "Shannon entropy of frame energy distribution; quantifies sudden bursts vs steady phonation."
    }
}

# Dynamically add MFCC and Delta MFCC descriptions
for i in range(1, 14):
    FEATURE_DICTIONARY[f"mfcc_{i}_mean"] = {
        "category": "Cepstral Biomarkers (MFCC)",
        "unit": "coeff",
        "description": f"Mean Mel-Frequency Cepstral Coefficient {i}; represents vocal tract filter shape."
    }
    FEATURE_DICTIONARY[f"mfcc_{i}_std"] = {
        "category": "Cepstral Biomarkers (MFCC)",
        "unit": "coeff",
        "description": f"Standard deviation of Mel-Frequency Cepstral Coefficient {i} over time."
    }
    FEATURE_DICTIONARY[f"delta_mfcc_{i}_mean"] = {
        "category": "Cepstral Dynamics (Delta-MFCC)",
        "unit": "coeff/s",
        "description": f"Mean first temporal derivative (velocity) of MFCC {i}."
    }
    FEATURE_DICTIONARY[f"delta_mfcc_{i}_std"] = {
        "category": "Cepstral Dynamics (Delta-MFCC)",
        "unit": "coeff/s",
        "description": f"Standard deviation of first temporal derivative of MFCC {i}."
    }

class AudioFeatureExtractor:
    """
    Extracts acoustic feature vectors from raw or preprocessed audio arrays.
    """
    def __init__(self, sr: int = 8000, n_mfcc: int = 13, fmin: float = 50.0, fmax: float = 500.0):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.fmin = fmin
        self.fmax = fmax
        self.feature_names = list(FEATURE_DICTIONARY.keys())

    def extract_features(self, y: np.ndarray, sr: Optional[int] = None) -> Dict[str, float]:
        """
        Extracts 78 acoustic features from a 1D audio waveform.
        Ensures all features are finite floats without NaNs or Infs.
        """
        if sr is None:
            sr = self.sr

        features: Dict[str, float] = {}

        # Safe defaults if audio is too short or empty
        if len(y) < int(0.2 * sr) or np.max(np.abs(y)) < 1e-4:
            for k in self.feature_names:
                features[k] = 0.0
            return features

        # 1. Pitch (F0) & Voiced Analysis using pyin
        hop_length = 256
        frame_length = 1024
        try:
            f0, voiced_flag, _ = librosa.pyin(
                y,
                fmin=self.fmin,
                fmax=self.fmax,
                sr=sr,
                frame_length=frame_length,
                hop_length=hop_length
            )
            v_f0 = f0[~np.isnan(f0)]
        except Exception as e:
            logger.warning(f"F0 extraction error: {e}")
            v_f0 = np.array([])
            voiced_flag = np.array([False])

        if len(v_f0) >= 3:
            features["f0_mean"] = float(np.mean(v_f0))
            features["f0_std"] = float(np.std(v_f0))
            features["f0_min"] = float(np.min(v_f0))
            features["f0_max"] = float(np.max(v_f0))
            features["f0_range"] = float(np.max(v_f0) - np.min(v_f0))

            periods = 1.0 / v_f0
            mean_period = float(np.mean(periods))

            # Jitter Local
            diff_p = np.abs(np.diff(periods))
            features["jitter_local"] = float((np.mean(diff_p) / mean_period) * 100.0) if mean_period > 0 else 0.0

            # Jitter RAP (Relative Average Perturbation)
            if len(periods) >= 3 and mean_period > 0:
                p_rap = np.abs(periods[1:-1] - (periods[:-2] + periods[1:-1] + periods[2:]) / 3.0)
                features["jitter_rap"] = float((np.mean(p_rap) / mean_period) * 100.0)
            else:
                features["jitter_rap"] = features["jitter_local"]

            # Jitter PPQ5 (5-point Period Perturbation Quotient)
            if len(periods) >= 5 and mean_period > 0:
                p_ppq = np.abs(periods[2:-2] - (periods[:-4] + periods[1:-3] + periods[2:-2] + periods[3:-1] + periods[4:]) / 5.0)
                features["jitter_ppq5"] = float((np.mean(p_ppq) / mean_period) * 100.0)
            else:
                features["jitter_ppq5"] = features["jitter_rap"]
        else:
            features["f0_mean"] = 0.0
            features["f0_std"] = 0.0
            features["f0_min"] = 0.0
            features["f0_max"] = 0.0
            features["f0_range"] = 0.0
            features["jitter_local"] = 0.0
            features["jitter_rap"] = 0.0
            features["jitter_ppq5"] = 0.0

        # 2. Shimmer & Amplitude Perturbation
        amps = []
        for i, flag in enumerate(voiced_flag):
            if flag:
                start = i * hop_length
                end = min(len(y), start + hop_length)
                if end > start:
                    frame = y[start:end]
                    peak_amp = float(np.max(np.abs(frame)))
                    amps.append(peak_amp)
        amps = np.array(amps)

        if len(amps) >= 3 and np.mean(amps) > 1e-4:
            mean_amp = float(np.mean(amps))
            diff_a = np.abs(np.diff(amps))
            features["shimmer_local"] = float((np.mean(diff_a) / mean_amp) * 100.0)

            # Shimmer dB
            ratios = amps[1:] / (amps[:-1] + 1e-8)
            ratios = ratios[ratios > 0]
            if len(ratios) > 0:
                features["shimmer_db"] = float(np.mean(np.abs(20.0 * np.log10(ratios))))
            else:
                features["shimmer_db"] = 0.0

            # Shimmer APQ3
            if len(amps) >= 3:
                a_apq3 = np.abs(amps[1:-1] - (amps[:-2] + amps[1:-1] + amps[2:]) / 3.0)
                features["shimmer_apq3"] = float((np.mean(a_apq3) / mean_amp) * 100.0)
            else:
                features["shimmer_apq3"] = features["shimmer_local"]

            # Shimmer APQ5
            if len(amps) >= 5:
                a_apq5 = np.abs(amps[2:-2] - (amps[:-4] + amps[1:-3] + amps[2:-2] + amps[3:-1] + amps[4:]) / 5.0)
                features["shimmer_apq5"] = float((np.mean(a_apq5) / mean_amp) * 100.0)
            else:
                features["shimmer_apq5"] = features["shimmer_apq3"]
        else:
            features["shimmer_local"] = 0.0
            features["shimmer_db"] = 0.0
            features["shimmer_apq3"] = 0.0
            features["shimmer_apq5"] = 0.0

        # 3. Harmonics-to-Noise Ratio (HNR) via Autocorrelation
        try:
            autocorr = np.correlate(y, y, mode="full")
            autocorr = autocorr[len(autocorr)//2:]
            min_lag = int(sr / self.fmax)
            max_lag = int(sr / self.fmin)
            if max_lag < len(autocorr) and autocorr[0] > 1e-8:
                r_max = np.max(autocorr[min_lag:max_lag]) / autocorr[0]
                r_max = np.clip(r_max, 1e-4, 0.9999)
                features["hnr"] = float(10.0 * np.log10(r_max / (1.0 - r_max)))
            else:
                features["hnr"] = 0.0
        except Exception:
            features["hnr"] = 0.0

        # 4. Spectral Features
        try:
            sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features["spectral_centroid_mean"] = float(np.mean(sc))
            features["spectral_centroid_std"] = float(np.std(sc))

            sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
            features["spectral_bandwidth_mean"] = float(np.mean(sb))
            features["spectral_bandwidth_std"] = float(np.std(sb))

            sro = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
            features["spectral_rolloff_mean"] = float(np.mean(sro))
            features["spectral_rolloff_std"] = float(np.std(sro))

            sf_measure = librosa.feature.spectral_flatness(y=y)[0]
            features["spectral_flatness_mean"] = float(np.mean(sf_measure))
            features["spectral_flatness_std"] = float(np.std(sf_measure))

            zcr = librosa.feature.zero_crossing_rate(y=y)[0]
            features["zero_crossing_rate_mean"] = float(np.mean(zcr))
            features["zero_crossing_rate_std"] = float(np.std(zcr))
        except Exception as e:
            logger.warning(f"Spectral features error: {e}")
            for k in ["spectral_centroid_mean", "spectral_centroid_std", "spectral_bandwidth_mean",
                      "spectral_bandwidth_std", "spectral_rolloff_mean", "spectral_rolloff_std",
                      "spectral_flatness_mean", "spectral_flatness_std", "zero_crossing_rate_mean",
                      "zero_crossing_rate_std"]:
                features[k] = 0.0

        # 5. RMS Energy & Energy Entropy
        try:
            rms = librosa.feature.rms(y=y)[0]
            features["rms_energy_mean"] = float(np.mean(rms))
            features["rms_energy_std"] = float(np.std(rms))

            # Energy Entropy
            rms_sum = np.sum(rms)
            if rms_sum > 1e-8:
                p = rms / rms_sum
                p = p[p > 1e-9]
                features["energy_entropy"] = float(-np.sum(p * np.log2(p)))
            else:
                features["energy_entropy"] = 0.0
        except Exception:
            features["rms_energy_mean"] = 0.0
            features["rms_energy_std"] = 0.0
            features["energy_entropy"] = 0.0

        # 6. MFCCs and Delta-MFCCs
        try:
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            delta_mfccs = librosa.feature.delta(mfccs)

            for i in range(self.n_mfcc):
                idx = i + 1
                features[f"mfcc_{idx}_mean"] = float(np.mean(mfccs[i]))
                features[f"mfcc_{idx}_std"] = float(np.std(mfccs[i]))
                features[f"delta_mfcc_{idx}_mean"] = float(np.mean(delta_mfccs[i]))
                features[f"delta_mfcc_{idx}_std"] = float(np.std(delta_mfccs[i]))
        except Exception as e:
            logger.warning(f"MFCC error: {e}")
            for i in range(1, self.n_mfcc + 1):
                features[f"mfcc_{i}_mean"] = 0.0
                features[f"mfcc_{i}_std"] = 0.0
                features[f"delta_mfcc_{i}_mean"] = 0.0
                features[f"delta_mfcc_{i}_std"] = 0.0

        # Numerical safety: sanitize all values
        for k in self.feature_names:
            v = features.get(k, 0.0)
            if not np.isfinite(v):
                features[k] = 0.0
            else:
                features[k] = float(v)

        return features

    def extract_from_file(self, audio_path: Union[str, Path]) -> Dict[str, float]:
        """Loads clean audio and extracts feature dict."""
        y, sr = sf.read(str(audio_path), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        return self.extract_features(y, sr)

def extract_dataset_features(
    cleaned_dir: str = "data/cleaned",
    processed_dir: str = "data/processed",
    plots_dir: str = "outputs/plots",
    reports_dir: str = "data/reports"
) -> pd.DataFrame:
    """
    Extracts features across all cleaned dataset files,
    saves features.csv, feature dictionary, manifest, and distribution plots.
    """
    clean_path = Path(cleaned_dir)
    proc_path = Path(processed_dir)
    plot_path = Path(plots_dir)
    rep_path = Path(reports_dir)

    proc_path.mkdir(parents=True, exist_ok=True)
    plot_path.mkdir(parents=True, exist_ok=True)
    rep_path.mkdir(parents=True, exist_ok=True)

    extractor = AudioFeatureExtractor()
    classes = ["Healthy", "Parkinsons"]
    records: List[Dict[str, Any]] = []

    print(f"Extracting acoustic features from: {clean_path.resolve()}")

    for class_name in classes:
        class_dir = clean_path / class_name
        audio_files = sorted(list(class_dir.glob("*.wav")))
        print(f"Extracting features from {len(audio_files)} files in '{class_name}'...")

        for file_path in audio_files:
            feat_dict = extractor.extract_from_file(file_path)
            record = {
                "filename": file_path.name,
                "class_label": class_name,
                "label": 0 if class_name == "Healthy" else 1,
                **feat_dict
            }
            records.append(record)

    df_features = pd.DataFrame(records)
    csv_path = proc_path / "features.csv"
    df_features.to_csv(csv_path, index=False)
    print(f"Saved {len(df_features)} feature rows to {csv_path}")

    # Save Feature Dictionary JSON & Markdown
    dict_json = proc_path / "feature_dictionary.json"
    with open(dict_json, "w", encoding="utf-8") as f:
        json.dump(FEATURE_DICTIONARY, f, indent=2)

    dict_md = proc_path / "feature_dictionary.md"
    with open(dict_md, "w", encoding="utf-8") as f:
        f.write("# VocalNeuro AI — Acoustic Feature Dictionary\n\n")
        f.write(f"Total Features Extracted: {len(FEATURE_DICTIONARY)}\n\n")
        f.write("| Feature Name | Category | Unit | Clinical/Acoustic Description |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        for k, v in FEATURE_DICTIONARY.items():
            f.write(f"| `{k}` | {v['category']} | {v['unit']} | {v['description']} |\n")

    # Generate Feature Distribution Visualizations
    generate_feature_visualizations(df_features, plot_path)

    # Manifest linking rows to source recordings
    manifest = {
        "total_recordings": len(df_features),
        "class_counts": df_features["class_label"].value_counts().to_dict(),
        "total_features": len(extractor.feature_names),
        "feature_names": extractor.feature_names,
        "features_csv": str(csv_path).replace("\\", "/"),
        "dictionary_json": str(dict_json).replace("\\", "/")
    }
    with open(rep_path / "feature_extraction_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return df_features

def generate_feature_visualizations(df: pd.DataFrame, plot_dir: Path):
    """Generates distribution and correlation plots for key biomarkers."""
    sns.set_theme(style="darkgrid")
    palette = {"Healthy": "#0d9488", "Parkinsons": "#f43f5e"}

    # 1. Class Balance Bar Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["class_label"].value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=palette, hue=counts.index, legend=False)
    ax.set_title("VocalNeuro AI: Cleaned Dataset Class Balance", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("Number of Recordings")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{v} ({v/len(df)*100:.1f}%)", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "class_balance.png", dpi=200)
    plt.close()

    # 2. Key Biomarkers Boxplots
    key_features = ["jitter_local", "shimmer_local", "hnr", "f0_std", "spectral_flatness_mean", "mfcc_1_mean"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for idx, feat in enumerate(key_features):
        if feat in df.columns:
            sns.boxplot(x="class_label", y=feat, data=df, ax=axes[idx], palette=palette, hue="class_label", legend=False)
            axes[idx].set_title(f"{feat.replace('_', ' ').title()}", fontweight="bold")
            axes[idx].set_xlabel("")
            axes[idx].set_ylabel(FEATURE_DICTIONARY.get(feat, {}).get("unit", ""))

    plt.suptitle("Acoustic Biomarker Distributions by Neurological Status", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(plot_dir / "biomarker_distributions.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 3. Correlation Heatmap of Selected Biomarkers
    sub_feats = ["f0_mean", "f0_std", "jitter_local", "shimmer_local", "hnr",
                 "spectral_centroid_mean", "rms_energy_mean", "mfcc_1_mean", "mfcc_2_mean", "label"]
    corr_df = df[[f for f in sub_feats if f in df.columns]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, ax=ax, square=True)
    ax.set_title("Biomarker Correlation Heatmap with Disease Label", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "biomarker_correlation_matrix.png", dpi=200)
    plt.close()

    print(f"Visualizations saved to: {plot_dir}")

if __name__ == "__main__":
    extract_dataset_features()
