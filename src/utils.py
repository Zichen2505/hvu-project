# ======== Utils ========
from pathlib import Path
import os, random, numpy as np
import pandas as pd

def rename_columns(df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    """
    Rename DataFrame columns using a mapping dictionary.
    Ignores keys not present in df.columns.
    """
    return df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

def ensure_dir(pathlike):
    """
    Make sure direction exists.
    """
    p = Path(pathlike)
    p.parent.mkdir(parents=True, exist_ok=True)

def check_unique_key(df: pd.DataFrame, key: str, name: str = "DataFrame") -> None:
    """
    Verify whether the specified key column is unique within the DataFrame.
    Prints results for quality assurance.
    """
    total_rows = len(df)
    unique_ids = df[key].nunique()
    if total_rows == unique_ids:
        print(f"[{name}] ✅ '{key}' is unique ({unique_ids} unique values).")
    else:
        dup_count = total_rows - unique_ids
        print(f"[{name}] ⚠️ '{key}' has {dup_count} duplicate(s). "
              f"Unique={unique_ids}, Total={total_rows}")
        dup_values = df[df.duplicated(key, keep=False)][key].unique()
        print(f"Duplicate IDs sample: {dup_values[:5]}")

def unify_string_columns(df: pd.DataFrame, exclude: list[str] = None) -> pd.DataFrame:
    """
    Strip leading/trailing spaces, standardize case, and replace empty strings with NaN
    for all object/string columns (except those in exclude).
    Returns a cleaned copy of the DataFrame.
    """
    if exclude is None:
        exclude = []
    cleaned = df.copy()
    obj_cols = cleaned.select_dtypes(include="object").columns
    for col in obj_cols:
        if col not in exclude:
            cleaned[col] = (cleaned[col]
                            .astype(str)
                            .str.strip()
                            .replace({"": pd.NA})
                            .str.lower())
    print(f"[clean] Normalized {len(obj_cols)} text columns (excluded: {exclude}).")
    return cleaned