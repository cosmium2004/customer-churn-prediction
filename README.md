# Customer Churn Prediction

Predicts customers at high risk of churning to prioritize retention.

## Tech stack
- Python, scikit-learn, pandas, imbalanced-learn (SMOTE), Matplotlib/Seaborn, Streamlit

## Quick start
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## What you get
- Synthetic demo dataset generator
- Training pipeline using SMOTE + ensemble (Random Forest + Gradient Boosting)
- Streamlit app showing accuracy, feature importances, and risk scores

## Notes
This demo uses a synthetic dataset to illustrate the pipeline. Replace the data loader with your production CSV or database connector as needed.

## Training script
You can train and save model artifacts using `train.py`.

Examples:

Generate synthetic data and save artifacts:
```bash
python train.py --out artifacts --rows 5000 --churn-rate 0.15
```

Train using your CSV (CSV must include a `churn` column):
```bash
python train.py --csv path/to/your.csv --out artifacts
```

Saved artifacts are written to the `artifacts/` directory and include `models.joblib`, optional `scaler.joblib`, and `features.json`.