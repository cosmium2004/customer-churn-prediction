from src.data_generator import generate_synthetic_data
from src.data_prep import prepare_features
from src.model import train_ensemble_with_smote


def test_pipeline_runs():
    df = generate_synthetic_data(n_samples=500)
    X_train, X_test, y_train, y_test, numeric_cols, scaler = prepare_features(df)
    assert scaler is not None
    result = train_ensemble_with_smote(X_train, y_train, X_test, y_test)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert "feature_importances" in result
