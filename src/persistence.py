import json
import joblib
from pathlib import Path


def save_artifacts(save_dir: str, models: dict, scaler, feature_cols: list):
    p = Path(save_dir)
    p.mkdir(parents=True, exist_ok=True)
    models_path = p / "models.joblib"
    scaler_path = p / "scaler.joblib"
    cols_path = p / "features.json"
    joblib.dump(models, models_path)
    if scaler is not None:
        joblib.dump(scaler, scaler_path)
    with open(cols_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f)

    return {"models": str(models_path), "scaler": str(scaler_path), "features": str(cols_path)}


def load_artifacts(save_dir: str):
    p = Path(save_dir)
    models_path = p / "models.joblib"
    scaler_path = p / "scaler.joblib"
    cols_path = p / "features.json"

    models = joblib.load(models_path)
    scaler = joblib.load(scaler_path)
    with open(cols_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    return {"models": models, "scaler": scaler, "feature_cols": feature_cols}
