"""
Automated Unit Tests for Dataset and Audio Preprocessing
"""

import os
import sys
import numpy as np
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_preprocessing import AudioPreprocessor

def test_dataset_directories_exist():
    raw_dir = PROJECT_ROOT / "data" / "raw" / "Voice_Dataset"
    clean_dir = PROJECT_ROOT / "data" / "cleaned"
    assert raw_dir.exists(), f"Raw dataset directory missing: {raw_dir}"
    assert (clean_dir / "Healthy").exists(), "Cleaned Healthy directory missing"
    assert (clean_dir / "Parkinsons").exists(), "Cleaned Parkinsons directory missing"

def test_preprocessor_synthetic_tone():
    preprocessor = AudioPreprocessor(target_sr=8000)
    # Generate 1-second 220Hz sine wave at 16000Hz (stereo)
    sr_orig = 16000
    t = np.linspace(0, 1.0, sr_orig, endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    stereo_tone = np.vstack([tone, tone])  # Shape: (2, 16000)

    import io, soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, stereo_tone.T, sr_orig, format="WAV")
    buf.seek(0)

    audio, sr, meta = preprocessor.load_and_validate(buf)
    assert meta["is_valid"] is True
    assert sr == 8000
    assert audio.ndim == 1
    assert len(audio) > 0
    assert meta["peak_after"] <= 1.0

def test_preprocessor_silent_audio():
    preprocessor = AudioPreprocessor(target_sr=8000)
    silent_audio = np.zeros(8000, dtype=np.float32)
    import io, soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, silent_audio, 8000, format="WAV")
    buf.seek(0)

    audio, sr, meta = preprocessor.load_and_validate(buf)
    assert meta["is_valid"] is False
    assert "silence" in meta["error"].lower()

def test_preprocessor_short_audio():
    preprocessor = AudioPreprocessor(target_sr=8000, min_duration=0.5)
    # Only 0.1s of audio
    short_audio = np.random.uniform(-0.1, 0.1, 800).astype(np.float32)
    import io, soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, short_audio, 8000, format="WAV")
    buf.seek(0)

    audio, sr, meta = preprocessor.load_and_validate(buf)
    assert meta["is_valid"] is False
    assert "shorter" in meta["error"].lower()
