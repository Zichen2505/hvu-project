# ======== Categorical EDA Toolkit ========
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, List, Dict, Tuple

def get_categorical_columns(df: pd.DataFrame) -> List[str]:
    """Identify categorical-like columns: object, category, bool."""
    return list(df.select_dtypes(include=["object", "category", "bool"]).columns)

def value_counts_with_stats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return a table for one categorical column: count, proportion, cumulative proportion."""
    vc = df[col].value_counts(dropna=False)
    idx = vc.index.to_series().astype(object).where(pd.notna(vc.index), other="<<MISSING>>")
    out = (
        pd.DataFrame({"category": idx.values, "count": vc.values})
        .assign(proportion=lambda x: x["count"] / x["count"].sum())
        .sort_values("count", ascending=False, ignore_index=True)
    )
    out["cum_proportion"] = out["proportion"].cumsum()
    return out

def column_summary_from_vc(vcdf: pd.DataFrame, rare_threshold: float = 0.01) -> dict:
    """Build summary metrics for a categorical column from its value-counts table."""
    total = vcdf["count"].sum()
    n_unique = len(vcdf)
    top1 = vcdf["proportion"].iat[0] if n_unique > 0 else 0.0
    top3 = vcdf["proportion"].head(3).sum() if n_unique >= 3 else vcdf["proportion"].sum()
    n_for_80pct = int((vcdf["cum_proportion"] <= 0.8).sum() + 1) if n_unique else 0
    tail_share_top10 = vcdf["proportion"].iloc[10:].sum() if n_unique > 10 else 0.0
    rare_mask = vcdf["proportion"] < rare_threshold
    rare_count = int(rare_mask.sum())
    rare_share = float(vcdf.loc[rare_mask, "proportion"].sum())
    is_long_tail = (n_for_80pct > 10) or (tail_share_top10 > 0.3) or (rare_share > 0.5)
    return {
        "n_unique": n_unique,
        "top1_share": round(top1, 4),
        "top3_share": round(top3, 4),
        "n_for_80pct": n_for_80pct,
        "tail_share_top10": round(tail_share_top10, 4),
        "rare_threshold": rare_threshold,
        "rare_count": rare_count,
        "rare_share": round(rare_share, 4),
        "is_long_tail": bool(is_long_tail),
        "total_count": int(total),
    }

def summarize_categoricals(
    df: pd.DataFrame,
    rare_threshold: float = 0.01,
    export_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Summarize all categorical columns."""
    cat_cols = get_categorical_columns(df)
    per_column_tables = {}
    summary_rows = []
    if export_dir is not None:
        Path(export_dir).mkdir(parents=True, exist_ok=True)
    for col in cat_cols:
        vcdf = value_counts_with_stats(df, col)
        per_column_tables[col] = vcdf
        if export_dir is not None:
            safe_name = col.replace("/", "_").replace("\\", "_")
            vcdf.to_csv(Path(export_dir) / f"{safe_name}__value_counts.csv", index=False, encoding="utf-8")
        summ = column_summary_from_vc(vcdf, rare_threshold=rare_threshold)
        summ["column"] = col
        summary_rows.append(summ)
    summary_df = (
        pd.DataFrame(summary_rows)
        .loc[:, ["column","total_count","n_unique","top1_share","top3_share","n_for_80pct",
                 "tail_share_top10","rare_threshold","rare_count","rare_share","is_long_tail"]]
        .sort_values(["is_long_tail","n_unique"], ascending=[False, False], ignore_index=True)
    )
    return summary_df, per_column_tables

def plot_topk_bar(df: pd.DataFrame, col: str, k: int = 20):
    """Plot Top-K categories for a given column."""
    vcdf = value_counts_with_stats(df, col).head(k)
    plt.figure(figsize=(10, 5))
    plt.bar(vcdf["category"].astype(str), vcdf["count"])
    plt.xticks(rotation=45, ha="right")
    plt.title(f"Top-{k} categories in `{col}`")
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

def hvu_profile_summary(
    df: pd.DataFrame,
    cols: list[str],
    target: str = "HVU",
    min_count: int = 50,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Summarize categorical feature distributions in relation to HVU (High-Value User) status.

    Each row represents one category of one column and includes:
        - column: Feature name
        - category: Category value
        - count: Number of users in that category
        - proportion: Share of total users in that feature
        - hvu_rate: Percentage of HVU users in that category
        - lift_vs_overall: HVU rate vs. overall HVU base rate (hvu_rate / base_rate)

    Parameters
    ----------
    df : pd.DataFrame
        The user-level dataset containing categorical and target columns.
    cols : list[str]
        The list of categorical columns to evaluate.
    target : str, default="HVU"
        Target binary variable (1 = HVU, 0 = non-HVU).
    min_count : int, default=50
        Minimum sample size required for a category to be included.
    verbose : bool, default=True
        Whether to print summary information (e.g., base rate, number of columns processed).

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame summarizing each categorical feature and its relationship to HVU.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")
    
    base_rate = df[target].mean()
    records = []

    for col in cols:
        if col not in df.columns:
            if verbose:
                print(f"⚠️ Column '{col}' not found — skipped.")
            continue

        cat_series = df[col].astype(object).where(df[col].notna(), other="<<MISSING>>")
        tmp = (
            pd.DataFrame({col: cat_series, target: df[target].astype(int)})
            .groupby(col)
            .agg(count=(target, "size"), hvu_rate=(target, "mean"))
            .reset_index()
            .rename(columns={col: "category"})
        )
        tmp["column"] = col
        tmp["proportion"] = tmp["count"] / tmp["count"].sum()
        tmp = tmp.query("count >= @min_count")
        tmp["lift_vs_overall"] = (tmp["hvu_rate"] / base_rate).round(3)
        records.append(tmp)

    if not records:
        print("⚠️ No valid categorical columns found or insufficient counts.")
        return pd.DataFrame()

    combined = pd.concat(records, ignore_index=True)
    combined = combined[
        ["column", "category", "count", "proportion", "hvu_rate", "lift_vs_overall"]
    ].sort_values(["lift_vs_overall", "hvu_rate"], ascending=False)

    if verbose:
        print(f"[Profile Summary] Processed {len(records)} columns | Base HVU rate = {base_rate:.3f}")

    return combined.reset_index(drop=True)