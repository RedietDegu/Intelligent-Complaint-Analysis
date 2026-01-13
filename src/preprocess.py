from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from .config import (
    PATHS,
    TARGET_PRODUCTS,
    NARRATIVE_COL_CANDIDATES,
    PRODUCT_COL_CANDIDATES,
    COMPLAINT_ID_CANDIDATES,
    ISSUE_CANDIDATES,
    SUBISSUE_CANDIDATES,
    COMPANY_CANDIDATES,
    STATE_CANDIDATES,
    DATE_CANDIDATES,
)
from .utils import pick_first_existing_column, basic_clean_text, word_count


def load_raw_dataset() -> pd.DataFrame:
    """
    Expects a single raw file in data/raw/ (csv or parquet).
    If you have multiple, rename the main one to something obvious.
    """
    raw_dir = PATHS.DATA_RAW
    files = list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No raw dataset found in {raw_dir}. Put CFPB dataset as CSV/parquet there."
        )
    # choose largest file
    files.sort(key=lambda p: p.stat().st_size, reverse=True)
    f = files[0]

    if f.suffix == ".csv":
        df = pd.read_csv(f, low_memory=False)
    else:
        df = pd.read_parquet(f)
    return df


def preprocess_and_eda(save_plots: bool = True) -> Path:
    df = load_raw_dataset()

    narrative_col = pick_first_existing_column(df, NARRATIVE_COL_CANDIDATES)
    product_col = pick_first_existing_column(df, PRODUCT_COL_CANDIDATES)
    complaint_id_col = pick_first_existing_column(df, COMPLAINT_ID_CANDIDATES)

    if narrative_col is None or product_col is None:
        raise ValueError(
            f"Could not find required columns. Found cols: {list(df.columns)[:30]}..."
        )

    # Optional metadata columns
    issue_col = pick_first_existing_column(df, ISSUE_CANDIDATES)
    sub_issue_col = pick_first_existing_column(df, SUBISSUE_CANDIDATES)
    company_col = pick_first_existing_column(df, COMPANY_CANDIDATES)
    state_col = pick_first_existing_column(df, STATE_CANDIDATES)
    date_col = pick_first_existing_column(df, DATE_CANDIDATES)

    print("Detected columns:")
    print(" product:", product_col)
    print(" narrative:", narrative_col)
    print(" complaint_id:", complaint_id_col)
    print(" issue:", issue_col, " sub_issue:", sub_issue_col)
    print(" company:", company_col, " state:", state_col, " date_received:", date_col)

    # Basic EDA: distribution across products
    prod_counts = df[product_col].value_counts(dropna=False).head(30)
    print("\nTop product counts:\n", prod_counts)

    # narrative presence
    has_narr = df[narrative_col].notna() & (df[narrative_col].astype(str).str.strip() != "")
    print("\nNarratives present:", int(has_narr.sum()), " / total:", len(df))

    # word count distribution
    wc = df.loc[has_narr, narrative_col].astype(str).apply(word_count)
    print("\nNarrative word-count summary:\n", wc.describe())

    if save_plots:
        PATHS.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

        # product distribution plot (top 15)
        plt.figure()
        prod_counts.head(15).plot(kind="bar")
        plt.title("Top 15 Products by Complaint Count")
        plt.xlabel("Product")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(PATHS.DATA_PROCESSED / "eda_product_distribution.png", dpi=150)

        # word count histogram
        plt.figure()
        wc.clip(upper=2000).plot(kind="hist", bins=50)
        plt.title("Narrative Word Count Distribution (clipped at 2000)")
        plt.xlabel("Word count")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(PATHS.DATA_PROCESSED / "eda_narrative_wordcount.png", dpi=150)

    # Filter to target products (handle plural variants)
    df[product_col] = df[product_col].astype(str).str.strip()
    filtered = df[df[product_col].isin(TARGET_PRODUCTS)].copy()

    # Remove empty narratives
    filtered = filtered[filtered[narrative_col].notna()].copy()
    filtered[narrative_col] = filtered[narrative_col].astype(str)
    filtered = filtered[filtered[narrative_col].str.strip() != ""].copy()

    # Clean narratives
    filtered["clean_narrative"] = filtered[narrative_col].apply(basic_clean_text)
    filtered = filtered[filtered["clean_narrative"].str.len() > 0].copy()

    # Create a stable complaint_id if missing
    if complaint_id_col is None:
        filtered["complaint_id"] = range(1, len(filtered) + 1)
    else:
        filtered["complaint_id"] = filtered[complaint_id_col]

    # Keep metadata fields (only if exist)
    out_cols = ["complaint_id", product_col, "clean_narrative"]
    rename_map = {product_col: "product"}

    if issue_col:
        out_cols.append(issue_col)
        rename_map[issue_col] = "issue"
    if sub_issue_col:
        out_cols.append(sub_issue_col)
        rename_map[sub_issue_col] = "sub_issue"
    if company_col:
        out_cols.append(company_col)
        rename_map[company_col] = "company"
    if state_col:
        out_cols.append(state_col)
        rename_map[state_col] = "state"
    if date_col:
        out_cols.append(date_col)
        rename_map[date_col] = "date_received"

    cleaned = filtered[out_cols].rename(columns=rename_map)

    # Save deliverable
    out_path = PATHS.DATA_PROCESSED / "filtered_complaints.csv"
    cleaned.to_csv(out_path, index=False)
    print(f"\nSaved filtered dataset: {out_path}  rows={len(cleaned)}")
    return out_path


if __name__ == "__main__":
    preprocess_and_eda(save_plots=True)

