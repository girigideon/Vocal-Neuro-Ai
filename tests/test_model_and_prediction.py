"""
Automated Tests for Model Loading, Inference, and Decision Logic
"""

import os
import sys
import numpy as np
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import ModelManager
from src.predict import get_screening_engine, NORMATIVE_THRESHOLDS

def test_model_manager_artifacts():
    manager = ModelManager.get_instance()
    pipeline, feature_names, metadata = manager.load_artifacts()

    assert pipeline is not None
    assert len(feature_names) == 78
    assert metadata["model_name"] == "SVM_RBF"
    assert "Healthy" in metadata["classes"]
    assert "Parkinsons" in metadata["classes"]

def test_three_category_logic_inconclusive():
    engine = get_screening_engine()
    # Extremely short signal -> Inconclusive
    short_signal = np.zeros(200, dtype=np.float32)
    res = engine.predict_audio(short_signal.tobytes())
    assert res["success"] is False
    assert res["category_badge"] == "inconclusive"
    assert "Inconclusive" in res["category_title"]

def test_three_category_logic_clean_sample():
    engine = get_screening_engine()
    sample_file = PROJECT_ROOT / "data" / "cleaned" / "Healthy" / "healthy_000.wav"
    assert sample_file.exists()

    res = engine.predict_audio(sample_file)
    assert res["success"] is True
    assert res["category_id"] in [1, 2, 3]
    assert res["model_prediction"] is not None
    assert "confidence_score" in res["model_prediction"]
    assert "instability_score" in res["acoustic_stability"]
