# ======== Numerical EDA Toolkit ========
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------- Step 1: Get numeric columns ----------
def get_numeric_columns(df: pd.DataFrame) -> list:
    """Return a list of numeric columns in the dataframe."""
    return df.select_dtypes(include=[np.number]).columns.tolist()

# ---------- Step 2: Compute extreme value statistics ----------
def compute_extreme_stats(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Compute min, max, quantiles, skewness, kurtosis for numeric columns."""
    results = []
    for col in cols:
        s = pd.to_numeric(df[col], errors='coerce').dropna()
        if s.empty:
            continue
        results.append({
            "column": col,
            "count": s.size,
            "min": s.min(),
            "p01": s.quantile(0.01),
            "p05": s.quantile(0.05),
            "p25": s.quantile(0.25),
            "median": s.median(),
            "p75": s.quantile(0.75),
            "p95": s.quantile(0.95),
            "p99": s.quantile(0.99),
            "max": s.max(),
            "mean": s.mean(),
            "std": s.std(),
            "skew": s.skew(),
            "kurtosis": s.kurtosis()
        })
    return pd.DataFrame(results).sort_values("skew", ascending=False).reset_index(drop=True)

# ---------- Step 3: Summarize distribution and detect outliers ----------
def summarize_distribution(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Summarize zero share, negative share, and outlier share for numeric columns."""
    summary = []
    for col in cols:
        s = pd.to_numeric(df[col], errors='coerce').dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        summary.append({
            "column": col,
            "zero_share": (s == 0).mean(),
            "neg_share": (s < 0).mean(),
            "outlier_share_iqr": ((s < lower) | (s > upper)).mean(),
            "outlier_share_pct": ((s < s.quantile(0.01)) | (s > s.quantile(0.99))).mean()
        })
    return pd.DataFrame(summary).sort_values("outlier_share_iqr", ascending=False).reset_index(drop=True)

# ---------- Step 4: Identify abnormal columns ----------
def detect_abnormal_columns(extreme_df: pd.DataFrame, dist_df: pd.DataFrame) -> pd.DataFrame:
    """Flag abnormal numeric columns and give suggestions."""
    records = []
    for _, row in extreme_df.iterrows():
        col = row["column"]
        skew = row["skew"]
        outliers = dist_df.loc[dist_df["column"] == col, "outlier_share_iqr"].values[0]
        zero_share = dist_df.loc[dist_df["column"] == col, "zero_share"].values[0]
        neg_share = dist_df.loc[dist_df["column"] == col, "neg_share"].values[0]

        triggers, suggestions = [], []

        if abs(skew) > 2:
            triggers.append(f"High skewness ({skew:.2f})")
            suggestions.append("Apply log/Box-Cox transform or binning.")
        if outliers > 0.05:
            triggers.append(f"High outlier share ({outliers:.0%})")
            suggestions.append("Consider IQR clipping or quantile trimming.")
        if zero_share > 0.5:
            triggers.append(f"High zero share ({zero_share:.0%})")
            suggestions.append("Consider zero-inflated model or binary feature.")
        if neg_share > 0:
            triggers.append(f"Contains negatives ({neg_share:.0%})")
            suggestions.append("Verify meaning of negatives or shift distribution.")

        if triggers:
            records.append({
                "column": col,
                "triggers": "; ".join(triggers),
                "suggestions": " ".join(suggestions)
            })

    return pd.DataFrame(records)

# ---------- Step 5: Plot numeric distributions inline ----------
def plot_numeric_distributions(df: pd.DataFrame, cols: list, bins: int = 30):
    """Show histogram and boxplot for each numeric column inline."""
    for col in cols:
        s = pd.to_numeric(df[col], errors='coerce').dropna()
        if s.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle(f"Distribution of {col}", fontsize=14)

        # Histogram
        axes[0].hist(s, bins=bins, edgecolor='black')
        axes[0].set_title("Histogram")
        axes[0].set_xlabel(col)
        axes[0].set_ylabel("Frequency")

        # Boxplot
        axes[1].boxplot(s, vert=True)
        axes[1].set_title("Boxplot")
        axes[1].set_ylabel(col)

        plt.show()