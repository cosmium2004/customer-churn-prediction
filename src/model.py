import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report


def train_ensemble_with_smote(X_train, y_train, X_test, y_test, random_state: int = 42):
    sm = SMOTE(random_state=random_state)
    Xs, ys = sm.fit_resample(X_train, y_train)

    rf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    gb = GradientBoostingClassifier(n_estimators=100, random_state=random_state)

    rf.fit(Xs, ys)
    gb.fit(Xs, ys)

    # average probability
    proba_rf = rf.predict_proba(X_test)[:, 1]
    proba_gb = gb.predict_proba(X_test)[:, 1]
    proba = 0.5 * proba_rf + 0.5 * proba_gb
    preds = (proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)

    # combined feature importances (aligned by index order)
    fi_rf = rf.feature_importances_
    fi_gb = gb.feature_importances_
    fi = 0.5 * fi_rf + 0.5 * fi_gb

    return {
        "rf": rf,
        "gb": gb,
        "probabilities": proba,
        "predictions": preds,
        "accuracy": acc,
        "report": report,
        "feature_importances": fi,
    }
