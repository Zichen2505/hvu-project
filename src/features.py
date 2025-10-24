# ======== Feature Engineering Toolkit ========
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from pathlib import Path
from math import log

from config import INTERIM_DIR

def build_feature_pipeline(df: pd.DataFrame, target="is_HVU"):
    """
    """
    # Columns selection
    features = [c for c in df.columns if c not in ("user_id","Monetary", target)]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in features if c not in num_cols]

    preproc = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=False), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ]
    )
    return preproc, num_cols, cat_cols


def prepare_purchase_features(purchase: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-level purchase data into user-level behavioral features.
    Includes:
        - RFM (Recency, Frequency, Monetary, AOV)
        - Tier1 (Tenure, PurchaseIntensity, MonetaryIntensity,
                 InterpurchaseVariability, CategoryBreadth,
                 CategoryEntropy, RepeatSKURatio)
    The output is saved as a CSV file and also returned as a DataFrame.
    """

    # --- 0. Setup ---
    output_path = INTERIM_DIR / "users_agg.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure correct dtype
    df = purchase.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["amount"] = df["unit_price"] * df["quantity"]

    # Define reference date (the day after the latest order)
    T_ref = df["order_date"].max() + pd.Timedelta(days=1)

    # --- 1. Basic RFM Aggregation ---
    grouped = df.groupby("survey_response_id", as_index=False).agg(
        last_order_date=("order_date", "max"),
        first_order_date=("order_date", "min"),
        order_count=("order_date", "count"),
        total_spend=("amount", "sum"),
    )

    grouped["RFM.Recency"] = (T_ref - grouped["last_order_date"]).dt.days
    grouped["RFM.Frequency"] = grouped["order_count"]
    grouped["RFM.Monetary"] = grouped["total_spend"]
    grouped["RFM.AOV"] = grouped["total_spend"] / grouped["order_count"]

    # --- 2. Tier1: Tenure ---
    grouped["Tier1.Tenure"] = (T_ref - grouped["first_order_date"]).dt.days

    # --- 3. Tier1: Purchase / Monetary Intensity ---
    grouped["Tier1.PurchaseIntensity"] = grouped["RFM.Frequency"] / grouped["Tier1.Tenure"].replace(0, np.nan)
    grouped["Tier1.MonetaryIntensity"] = grouped["RFM.Monetary"] / grouped["Tier1.Tenure"].replace(0, np.nan)

    # --- 4. Tier1: Interpurchase Variability ---
    interpurchase_stats = []
    for uid, sub in df.groupby("survey_response_id"):
        dates = sub["order_date"].sort_values().unique()
        if len(dates) <= 1:
            interpurchase_stats.append((uid, 0))
        else:
            intervals = np.diff(dates).astype("timedelta64[D]").astype(float)
            variability = np.std(intervals) / np.mean(intervals) if np.mean(intervals) != 0 else 0
            interpurchase_stats.append((uid, variability))
    inter_df = pd.DataFrame(interpurchase_stats, columns=["survey_response_id", "Tier1.InterpurchaseVariability"])
    grouped = grouped.merge(inter_df, on="survey_response_id", how="left")

    # --- 5. Tier1: Category Breadth + Entropy ---
    cat_features = []
    for uid, sub in df.groupby("survey_response_id"):
        cat_counts = sub["category"].value_counts(normalize=True)
        breadth = cat_counts.size
        entropy = -sum(p * log(p + 1e-12) for p in cat_counts)  # +1e-12 avoids log(0)
        cat_features.append((uid, breadth, entropy))
    cat_df = pd.DataFrame(cat_features, columns=["survey_response_id", "Tier1.CategoryBreadth", "Tier1.CategoryEntropy"])
    grouped = grouped.merge(cat_df, on="survey_response_id", how="left")

    # --- 6. Tier1: Repeat-SKU Ratio ---
    sku_features = []
    for uid, sub in df.groupby("survey_response_id"):
        sku_counts = sub["product_code"].value_counts()
        total_unique = sku_counts.size
        repeated = (sku_counts >= 2).sum()
        ratio = repeated / total_unique if total_unique > 0 else 0
        sku_features.append((uid, ratio))
    sku_df = pd.DataFrame(sku_features, columns=["survey_response_id", "Tier1.RepeatSKURatio"])
    grouped = grouped.merge(sku_df, on="survey_response_id", how="left")

    # --- 7. Cleanup + Save ---
    # Drop intermediate columns to keep only meaningful features
    drop_cols = ["last_order_date", "first_order_date", "order_count", "total_spend"]
    features = grouped.drop(columns=drop_cols)

    # Save as CSV
    features.to_csv(output_path, index=False)
    print(f"[features] Saved user-level features → {output_path}")
    print(f"[features] Total users: {features.shape[0]} | Columns: {features.shape[1]}")

    # Quick summary preview
    print(features.describe(include='all').T.head(12))

    return features
