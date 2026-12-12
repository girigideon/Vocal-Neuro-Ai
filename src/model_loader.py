"""
VocalNeuro AI - Safe Model Loader
Loads trained pipelines, scalers, and metadata relative to the project root.
Validates model integrity, feature dimensions, and provides singleton caching
to eliminate redundant disk reads in the Flask application.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import joblib
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class ModelLoadError(Exception):
    """Raised when an artifact is missing, corrupted, or incompatible."""
    pass

class ModelManager:
    _instance: Optional["ModelManager"] = None
    _pipeline: Optional[Pipeline] = None
    _feature_names: Optional[List[str]] = None
    _metadata: Optional[Dict[str, Any]] = None

    def __init__(self, base_dir: Optional[Path] = None):
        if base_dir is None:
            # Anchor to project root (parent of src/)
            self.base_dir = Path(__file__).resolve().parent.parent
        else:
            self.base_dir = Path(base_dir)

        self.models_dir = self.base_dir / "models"
        self.pipeline_path = self.models_dir / "preprocessors" / "pipeline.joblib"
        self.feature_names_path = self.models_dir / "metadata" / "feature_names.json"
        self.metadata_path = self.models_dir / "metadata" / "model_metadata.json"

    @classmethod
    def get_instance(cls, base_dir: Optional[Path] = None) -> "ModelManager":
        if cls._instance is None:
            cls._instance = cls(base_dir=base_dir)
        return cls._instance

    def verify_artifacts_exist(self) -> bool:
        """Verifies that all required model and metadata files exist."""
        required = [
            ("Pipeline artifact", self.pipeline_path),
            ("Feature names specification", self.feature_names_path),
            ("Model metadata & thresholds", self.metadata_path)
        ]
        for name, path in required:
            if not path.exists():
                raise ModelLoadError(f"{name} not found at expected path: {path}")
            if path.stat().st_size == 0:
                raise ModelLoadError(f"{name} at {path} is empty (0 bytes).")
        return True

    def load_artifacts(self, force_reload: bool = False) -> Tuple[Pipeline, List[str], Dict[str, Any]]:
        """
        Loads and validates pipeline, feature list, and metadata.
        Caches in memory for subsequent server requests.
        """
        if not force_reload and self._pipeline is not None and self._feature_names is not None and self._metadata is not None:
            return self._pipeline, self._feature_names, self._metadata

        self.verify_artifacts_exist()

        try:
            logger.info(f"Loading pipeline from: {self.pipeline_path}")
            pipeline = joblib.load(self.pipeline_path)
        except Exception as e:
            raise ModelLoadError(f"Failed to deserialize pipeline artifact: {str(e)}")

        try:
            with open(self.feature_names_path, "r", encoding="utf-8") as f:
                feature_names = json.load(f)
            if not isinstance(feature_names, list) or len(feature_names) == 0:
                raise ModelLoadError("Invalid feature_names.json: must be a non-empty list of feature strings.")
        except Exception as e:
            raise ModelLoadError(f"Failed to read feature names: {str(e)}")

        try:
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            raise ModelLoadError(f"Failed to read model metadata: {str(e)}")

        # Validate pipeline components
        if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
            raise ModelLoadError("Loaded pipeline does not implement required 'predict' and 'predict_proba' methods.")

        # Cache artifacts
        self._pipeline = pipeline
        self._feature_names = feature_names
        self._metadata = metadata

        logger.info(f"Model artifacts loaded successfully. Model: {metadata.get('model_name')}, Features: {len(feature_names)}")
        return self._pipeline, self._feature_names, self._metadata

    def get_pipeline(self) -> Pipeline:
        if self._pipeline is None:
            self.load_artifacts()
        return self._pipeline

    def get_feature_names(self) -> List[str]:
        if self._feature_names is None:
            self.load_artifacts()
        return self._feature_names

    def get_metadata(self) -> Dict[str, Any]:
        if self._metadata is None:
            self.load_artifacts()
        return self._metadata

def get_loaded_model():
    """Convenience functional interface."""
    manager = ModelManager.get_instance()
    return manager.load_artifacts()

if __name__ == "__main__":
    try:
        manager = ModelManager()
        pipeline, feats, meta = manager.load_artifacts()
        print(f"Artifact verification passed!")
        print(f"Model Name: {meta.get('model_name')}")
        print(f"Feature count: {len(feats)}")
        print(f"Classes: {meta.get('classes')}")
        print("Model loader test successful.")
    except Exception as e:
        print(f"Model loader test FAILED: {e}", file=sys.stderr)
        sys.exit(1)
