import os
import io
from typing import Union, IO
import pandas as pd


def load_csv(path: Union[str, os.PathLike, IO], target_column: str = "churn"):
    """Load a CSV from a file path or a file-like object (e.g. Streamlit UploadedFile).

    Returns a cleaned DataFrame and validates presence of `target_column`.
    """
    if hasattr(path, "read"):
        # file-like (UploadedFile)
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(str(path))

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in CSV")

    # Basic cleanup
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    # fill simple missing values for demo
    for col in df.select_dtypes(include=["number"]).columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna("unknown")

    return df
