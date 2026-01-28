#!/usr/bin/env python
import argparse
from pathlib import Path

from src.data_generator import generate_synthetic_data
from src.data_loader import load_csv
from src.data_prep import prepare_features
from src.model import train_ensemble_with_smote
from src.persistence import save_artifacts


def main():
    parser = argparse.ArgumentParser(description="Train churn model and save artifacts")
    parser.add_argument("--csv", help="Path to CSV file (optional). If omitted, generate synthetic data.")
    parser.add_argument("--out", default="artifacts", help="Output directory for saved artifacts")
    parser.add_argument("--rows", type=int, default=5000, help="Rows when generating synthetic data")
    parser.add_argument("--churn-rate", type=float, default=0.15, help="Churn rate for synthetic data")
    args = parser.parse_args()

    if args.csv:
        df = load_csv(args.csv)
    else:
        df = generate_synthetic_data(n_samples=args.rows, churn_rate=args.churn_rate)

    X_train, X_test, y_train, y_test, numeric_cols, scaler = prepare_features(df)
    result = train_ensemble_with_smote(X_train, y_train, X_test, y_test)

    # save models + scaler + feature columns
    models = {"rf": result["rf"], "gb": result["gb"]}
    out = save_artifacts(args.out, models=models, scaler=scaler, feature_cols=X_train.columns.tolist())
    print("Training finished. Artifacts saved:", out)


if __name__ == "__main__":
    main()
