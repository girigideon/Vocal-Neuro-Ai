"""
Automated Unit Tests for Acoustic Feature Extraction
"""

import os
import sys
import numpy as np
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import AudioFeatureExtractor, FEATURE_DICTIONARY

def test_feature_extractor_dimension_and_finite():
    extractor = AudioFeatureExtractor(sr=8000)
    assert len(extractor.feature_names) == 78
    assert len(FEATURE_DICTIONARY) == 78

    # Synthetic periodic vowel-like signal (200Hz fundamental + harmonics)
    sr = 8000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    y = (0.6 * np.sin(2 * np.pi * 200 * t) +
         0.3 * np.sin(2 * np.pi * 400 * t) +
         0.1 * np.sin(2 * np.pi * 600 * t)).astype(np.float32)

    features = extractor.extract_features(y, sr)
    assert len(features) == 78

    for k, v in features.items():
        assert np.isfinite(v), f"Feature {k} is not finite: {v}"
        assert not np.isnan(v), f"Feature {k} is NaN"

    # F0 should be close to 200 Hz
    assert 180 <= features["f0_mean"] <= 220

def test_empty_audio_handling():
    extractor = AudioFeatureExtractor(sr=8000)
    empty_y = np.array([], dtype=np.float32)
    features = extractor.extract_features(empty_y, 8000)
    assert len(features) == 78
    for k, v in features.items():
        assert v == 0.0
