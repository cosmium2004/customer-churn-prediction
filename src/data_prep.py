from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd


def prepare_features(df: pd.DataFrame, target: str = "churn", test_size: float = 0.25, random_state: int = 42):
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    X_train_num = scaler.fit_transform(X_train[numeric_cols])
    X_test_num = scaler.transform(X_test[numeric_cols])

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_cols] = X_train_num
    X_test_scaled[numeric_cols] = X_test_num

    return X_train_scaled, X_test_scaled, y_train, y_test, numeric_cols, scaler
