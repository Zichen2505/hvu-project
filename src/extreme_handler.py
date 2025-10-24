# ======== Extreme Value Handler ========
import pandas as pd
import numpy as np

# ---------- STEP 1: generate action suggestions ----------
def suggest_extreme_actions(abnormal_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate recommended actions based on abnormal_df output.
    This translates triggers into structured action plans.
    """
    actions = []
    for _, row in abnormal_df.iterrows():
        col = row["column"]
        triggers = row["triggers"]

        # default action placeholders
        action = None
        details = []

        if "High skewness" in triggers:
            action = "log_transform"
            details.append("Apply np.log1p() if all values >= 0.")
        if "High outlier share" in triggers:
            action = "clip"
            details.append("Clip to 1st–99th percentile.")
        if "High zero share" in triggers:
            # you can add an indicator column instead of transforming
            details.append("Create binary zero-indicator column.")
            # keep existing action or mark as additional
            action = action + "+zero_split" if action else "zero_split"
        if "Contains negatives" in triggers:
            action = "shift"
            details.append("Shift distribution to make all values >= 1.")

        actions.append({
            "column": col,
            "recommended_action": action,
            "details": " | ".join(details)
        })

    return pd.DataFrame(actions)

# ---------- STEP 2: apply transformations ----------
def apply_extreme_fixes(df: pd.DataFrame,
                        action_plan: pd.DataFrame,
                        execute: list[str] = None) -> pd.DataFrame:
    """
    Apply suggested fixes to dataframe.
    Parameters:
        df: original DataFrame
        action_plan: output of suggest_extreme_actions()
        execute: list of columns to transform (None = apply to all)
    Returns:
        A new DataFrame with transformations applied.
    """
    df_fixed = df.copy()
    for _, row in action_plan.iterrows():
        col = row["column"]
        action = row["recommended_action"]

        # skip columns not selected
        if execute is not None and col not in execute:
            continue

        s = pd.to_numeric(df_fixed[col], errors="coerce")

        # shift (if negative values exist)
        if action and "shift" in action:
            min_val = s.min()
            if min_val <= 0:
                shift_amount = abs(min_val) + 1
                df_fixed[col] = s + shift_amount
                print(f"[shift] {col}: shifted by +{shift_amount:.2f}")

        # log transform (only if all values >= 0)
        if action and "log_transform" in action:
            if (s >= 0).all():
                df_fixed[col] = np.log1p(s)
                print(f"[log] {col}: applied log1p transform")
            else:
                print(f"[log] {col}: skipped (contains negatives)")

        # clip extreme outliers
        if action and "clip" in action:
            lower = s.quantile(0.01)
            upper = s.quantile(0.99)
            df_fixed[col] = s.clip(lower=lower, upper=upper)
            print(f"[clip] {col}: clipped to [{lower:.2f}, {upper:.2f}]")

        # zero split (optional feature creation)
        if action and "zero_split" in action:
            zero_col = f"{col}_is_zero"
            df_fixed[zero_col] = (s == 0).astype(int)
            print(f"[zero_split] {col}: created binary column '{zero_col}'")

    return df_fixed