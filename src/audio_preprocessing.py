"""
VocalNeuro AI - Audio Preprocessing Pipeline
Handles audio validation, mono conversion, resampling (8000 Hz), silence trimming,
safe amplitude normalization, and numerical stability checks.
"""

import os
import io
import json
import logging
import hashlib
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union

import numpy as np
import soundfile as sf
import librosa
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 8000
MIN_DURATION_SECONDS = 0.5
MAX_DURATION_SECONDS = 30.0
PEAK_NORMALIZATION_LEVEL = 0.95
TOP_DB_SILENCE_TRIM = 25.0

class AudioPreprocessor:
    """
    Standardized audio preprocessor used across training, evaluation, and production inference.
    """
    def __init__(
        self,
        target_sr: int = TARGET_SAMPLE_RATE,
        min_duration: float = MIN_DURATION_SECONDS,
        max_duration: float = MAX_DURATION_SECONDS,
        peak_level: float = PEAK_NORMALIZATION_LEVEL,
        trim_top_db: float = TOP_DB_SILENCE_TRIM
    ):
        self.target_sr = target_sr
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.peak_level = peak_level
        self.trim_top_db = trim_top_db

    def load_and_validate(
        self,
        audio_source: Union[str, Path, io.BytesIO, bytes]
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """
        Loads audio from a file path, BytesIO, or raw bytes.
        Validates content, converts to mono, resamples if necessary,
        trims leading/trailing silence, and normalizes amplitude.

        Returns:
            (audio_signal, sample_rate, metadata_dict)
        """
        metadata: Dict[str, Any] = {
            "is_valid": True,
            "error": None,
            "original_sr": None,
            "original_channels": None,
            "original_duration": 0.0,
            "clean_duration": 0.0,
            "trimmed_duration": 0.0,
            "peak_before": 0.0,
            "peak_after": 0.0,
            "rms_energy": 0.0
        }

        try:
            # Load audio using soundfile or librosa
            if isinstance(audio_source, (str, Path)):
                filepath = Path(audio_source)
                if not filepath.exists() or filepath.stat().st_size == 0:
                    metadata["is_valid"] = False
                    metadata["error"] = "File is missing or empty (0 bytes)."
                    return np.array([]), self.target_sr, metadata
                y, sr = librosa.load(str(filepath), sr=None, mono=False)
            elif isinstance(audio_source, io.BytesIO):
                audio_source.seek(0)
                y, sr = sf.read(audio_source, dtype="float32", always_2d=True)
                y = y.T  # Shape: (channels, samples)
                if y.shape[0] == 1:
                    y = y.squeeze(0)
            elif isinstance(audio_source, bytes):
                buf = io.BytesIO(audio_source)
                y, sr = sf.read(buf, dtype="float32", always_2d=True)
                y = y.T
                if y.shape[0] == 1:
                    y = y.squeeze(0)
            else:
                metadata["is_valid"] = False
                metadata["error"] = f"Unsupported audio input type: {type(audio_source)}"
                return np.array([]), self.target_sr, metadata

        except Exception as e:
            # Fallback to librosa if soundfile failed on stream
            try:
                if isinstance(audio_source, (io.BytesIO, bytes)):
                    buf = audio_source if isinstance(audio_source, io.BytesIO) else io.BytesIO(audio_source)
                    buf.seek(0)
                    y, sr = librosa.load(buf, sr=None, mono=False)
                else:
                    raise e
            except Exception as e_fallback:
                metadata["is_valid"] = False
                metadata["error"] = f"Failed to decode audio: {str(e_fallback)}"
                return np.array([]), self.target_sr, metadata

        # Inspect channels and convert to mono
        if y.ndim > 1:
            metadata["original_channels"] = y.shape[0]
            # Convert multi-channel to mono via mean
            y = np.mean(y, axis=0)
        else:
            metadata["original_channels"] = 1

        metadata["original_sr"] = int(sr)
        orig_dur = len(y) / float(sr)
        metadata["original_duration"] = float(round(orig_dur, 4))

        # Check for NaN / Inf
        if not np.isfinite(y).all():
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

        # Check for absolute silence (all zeros or near zero)
        max_abs = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
        metadata["peak_before"] = max_abs
        if max_abs < 1e-4:
            metadata["is_valid"] = False
            metadata["error"] = "Audio recording contains silence or negligible energy."
            return np.array([]), self.target_sr, metadata

        # Resample if sample rate differs from target_sr (8000 Hz)
        if sr != self.target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr)
            sr = self.target_sr

        # Trim leading and trailing silence
        try:
            trimmed_y, index = librosa.effects.trim(y, top_db=self.trim_top_db)
            if len(trimmed_y) >= int(self.min_duration * sr):
                y = trimmed_y
        except Exception:
            pass  # Keep untrimmed if trimming failed

        # Check duration bounds
        dur = len(y) / float(sr)
        metadata["clean_duration"] = float(round(dur, 4))
        if dur < self.min_duration:
            metadata["is_valid"] = False
            metadata["error"] = f"Audio duration ({dur:.2f}s) is shorter than minimum required ({self.min_duration:.1f}s)."
            return np.array([]), self.target_sr, metadata

        if dur > self.max_duration:
            # Crop to max duration for safety
            y = y[: int(self.max_duration * sr)]
            dur = len(y) / float(sr)
            metadata["clean_duration"] = float(round(dur, 4))

        # Amplitude Normalization (Peak normalization to target level)
        current_peak = float(np.max(np.abs(y)))
        if current_peak > 1e-5:
            y = y * (self.peak_level / current_peak)
        
        # Ensure clipping prevention
        y = np.clip(y, -1.0, 1.0)
        metadata["peak_after"] = float(np.max(np.abs(y)))
        metadata["rms_energy"] = float(np.sqrt(np.mean(y**2)))

        return y.astype(np.float32), sr, metadata

    def process_and_save(
        self,
        input_file: Union[str, Path],
        output_file: Union[str, Path]
    ) -> Dict[str, Any]:
        """
        Preprocesses an audio file and saves the cleaned WAV file to disk.
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        audio, sr, meta = self.load_and_validate(input_file)
        if meta["is_valid"]:
            sf.write(str(output_path), audio, sr, subtype="PCM_16")
            meta["saved_path"] = str(output_path).replace("\\", "/")
        else:
            meta["saved_path"] = None

        return meta

def run_dataset_cleaning(
    raw_dir: str = "data/raw/Voice_Dataset",
    cleaned_dir: str = "data/cleaned",
    reports_dir: str = "data/reports",
    deduplicate: bool = True
) -> Dict[str, Any]:
    """
    Cleans raw dataset, deduplicates identical recordings,
    saves cleaned audio, and writes manifest and summary reports.
    """
    raw_path = Path(raw_dir)
    clean_path = Path(cleaned_dir)
    rep_path = Path(reports_dir)

    clean_path.mkdir(parents=True, exist_ok=True)
    rep_path.mkdir(parents=True, exist_ok=True)

    preprocessor = AudioPreprocessor(target_sr=TARGET_SAMPLE_RATE)
    classes = ["Healthy", "Parkinsons"]
    
    seen_hashes = {}
    manifest_records = []
    clean_counts = {"Healthy": 0, "Parkinsons": 0}
    skipped_duplicates = 0
    skipped_corrupted = 0

    print(f"Starting dataset cleaning from: {raw_path.resolve()}")

    for class_name in classes:
        in_class_dir = raw_path / class_name
        out_class_dir = clean_path / class_name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        audio_files = sorted(list(in_class_dir.glob("*.wav")))
        print(f"Processing {len(audio_files)} files for class '{class_name}'...")

        for file_path in audio_files:
            # Compute raw hash
            with open(file_path, "rb") as f:
                f_hash = hashlib.sha256(f.read()).hexdigest()

            is_dup = False
            first_occurrence = None
            if f_hash in seen_hashes:
                is_dup = True
                first_occurrence = seen_hashes[f_hash]
                skipped_duplicates += 1
            else:
                seen_hashes[f_hash] = file_path.name

            # If deduplication is active and this is a duplicate, skip saving clean duplicate
            if deduplicate and is_dup:
                manifest_records.append({
                    "original_filename": file_path.name,
                    "class_label": class_name,
                    "is_duplicate": True,
                    "duplicate_of": first_occurrence,
                    "is_cleaned": False,
                    "clean_filename": None,
                    "status": "Skipped (Duplicate)",
                    "error": None,
                    "raw_hash": f_hash,
                    "duration_seconds": None,
                    "rms_energy": None
                })
                continue

            # Process audio
            clean_filename = file_path.name
            out_file = out_class_dir / clean_filename
            meta = preprocessor.process_and_save(file_path, out_file)

            if meta["is_valid"]:
                clean_counts[class_name] += 1
                status = "Cleaned & Saved"
            else:
                skipped_corrupted += 1
                status = "Failed Validation"

            manifest_records.append({
                "original_filename": file_path.name,
                "class_label": class_name,
                "is_duplicate": False,
                "duplicate_of": None,
                "is_cleaned": meta["is_valid"],
                "clean_filename": clean_filename if meta["is_valid"] else None,
                "status": status,
                "error": meta.get("error"),
                "raw_hash": f_hash,
                "duration_seconds": meta.get("clean_duration"),
                "rms_energy": meta.get("rms_energy")
            })

    # Save manifest DataFrame
    df_manifest = pd.DataFrame(manifest_records)
    manifest_csv = rep_path / "preprocessing_manifest.csv"
    df_manifest.to_csv(manifest_csv, index=False)

    summary = {
        "raw_total_files": len(manifest_records),
        "deduplicated": deduplicate,
        "clean_unique_files_saved": sum(clean_counts.values()),
        "clean_by_class": clean_counts,
        "duplicates_filtered": skipped_duplicates,
        "corrupted_or_invalid": skipped_corrupted,
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "manifest_path": str(manifest_csv).replace("\\", "/")
    }

    summary_json = rep_path / "cleaning_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDataset cleaning completed successfully!")
    print(f"Clean Unique Files Saved: {summary['clean_unique_files_saved']}")
    print(f"Healthy: {clean_counts['Healthy']} | Parkinsons: {clean_counts['Parkinsons']}")
    print(f"Duplicates filtered out: {skipped_duplicates}")
    print(f"Manifest saved to: {manifest_csv}")
    print(f"Summary saved to: {summary_json}")

    return summary

if __name__ == "__main__":
    run_dataset_cleaning()
