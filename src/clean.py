# ======== Data Cleaning Toolkit========
import pandas as pd
from typing import Optional


def drop_missing_rows(df: pd.DataFrame, cols: list[str], how: str = "any") -> pd.DataFrame:
    """
    Drop rows where specified columns are missing.
    
    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame.
    cols : list of str
        Columns to check for missing values.
    how : str, optional, default 'any'
        - 'any': drop rows if **any** of the specified columns are missing.
        - 'all': drop rows if **all** of the specified columns are missing.
    
    Returns
    -------
    pd.DataFrame
        A new DataFrame with rows dropped.
    """
    before = len(df)
    df = df.dropna(subset=cols, how=how).copy()
    after = len(df)
    print(f"[clean] Dropped {before - after} rows where {cols} were missing.")
    return df

def fill_missing_by_mode(df: pd.DataFrame, target_col: str, group_col: str) -> pd.DataFrame:
    """
    Fill missing values in `target_col` using the mode (most frequent value) 
    within groups defined by `group_col`.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    target_col : str
        The column with missing values to fill.
    group_col : str
        The column to group by when computing the mode.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with missing values in `target_col` filled based on 
        the mode within each `group_col`.

    Example
    -------
    >>> purchase_clean = fill_missing_by_mode(purchase_clean, "category", "product_code")
    """

    # Compute mode for each group
    mode_map = (
        df.dropna(subset=[target_col])
        .groupby(group_col)[target_col]
        .agg(lambda x: x.mode().iat[0] if not x.mode().empty else None)
    )

    # Fill missing values based on the mode of the group
    df[target_col] = df.apply(
        lambda row: mode_map[row[group_col]]
        if pd.isna(row[target_col]) and row[group_col] in mode_map
        else row[target_col],
        axis=1
    )

    return df

def deduplicate_by_completeness(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """
    Deduplicate rows by keeping the most 'complete' record for each key.
    Completeness is measured by number of non-null fields.
    """
    nonnull_counts = df.notna().sum(axis=1)
    df = df.assign(_nonnull=nonnull_counts)
    df = (
        df.sort_values([key, "_nonnull"], ascending=[True, False])
        .drop_duplicates(subset=[key], keep="first")
        .drop(columns="_nonnull")
        .reset_index(drop=True)
    )
    return df