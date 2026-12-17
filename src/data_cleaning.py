
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_PATH = DATA_DIR / "netflix_titles.csv"
CLEANED_PATH = DATA_DIR / "netflix_cleaned.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# ==========================================
# 3. INSPECT DATASET
# ==========================================

def inspect_dataset(df):

    print("\n----- DATASET INFORMATION -----")
    df.info()

    print("\n----- FIRST 5 RECORDS -----")
    print(df.head())

    print("\n----- STATISTICAL SUMMARY -----")
    print(df.describe(include="all").T)


# ==========================================
# 4. CHECK MISSING VALUES
# ==========================================

def analyze_missing_values(df):

    missing_data = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    print("\n----- MISSING VALUES -----")
    print(missing_data)

    missing_data.to_csv(
        OUTPUT_DIR / "missing_values_before.csv"
    )

    return missing_data


# ==========================================
# 5. CHECK DUPLICATE RECORDS
# ==========================================

def analyze_duplicates(df):

    print("\nExact duplicate records:",
          df.duplicated().sum())

    if "show_id" in df.columns:

        print(
            "Duplicate show IDs:",
            df["show_id"].duplicated().sum()
        )


# ==========================================
# 6. STANDARDIZE COLUMN NAMES
# ==========================================

def standardize_columns(df):

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    return df


# ==========================================
# 7. REMOVE DUPLICATES
# ==========================================

def remove_duplicates(df):

    initial_rows = len(df)

    df = df.drop_duplicates()

    if "show_id" in df.columns:

        df = df.drop_duplicates(
            subset=["show_id"],
            keep="first"
        )

    removed_rows = initial_rows - len(df)

    print("\nDuplicate records removed:", removed_rows)

    return df


# ==========================================
# 8. CLEAN TEXT AND CATEGORICAL DATA
# ==========================================

def clean_text_columns(df):

    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

        df[column] = df[column].replace(
            r"^\s*$",
            pd.NA,
            regex=True
        )

    # Standardize content type
    if "type" in df.columns:

        df["type"] = (
            df["type"]
            .str.lower()
            .map({
                "movie": "Movie",
                "tv show": "TV Show"
            })
            .fillna(df["type"])
        )

    # Standardize rating
    if "rating" in df.columns:

        df["rating"] = df["rating"].str.upper()

    return df


# ==========================================
# 9. HANDLE MISSING VALUES
# ==========================================

def handle_missing_values(df):

    text_columns = [
        "director",
        "cast",
        "country",
        "listed_in",
        "description"
    ]

    for column in text_columns:

        if column in df.columns:

            df[column] = df[column].fillna("Unknown")

    if "rating" in df.columns:

        df["rating"] = df["rating"].fillna("Not Rated")

    if "duration" in df.columns:

        df["duration"] = df["duration"].fillna("Unknown")

    return df


# ==========================================
# 10. TRANSFORM DATE COLUMNS
# ==========================================

def transform_date_columns(df):

    if "date_added" in df.columns:

        df["date_added"] = pd.to_datetime(
            df["date_added"],
            errors="coerce"
        )

        df["added_year"] = df["date_added"].dt.year

        df["added_month"] = df["date_added"].dt.month

        df["added_month_name"] = (
            df["date_added"].dt.month_name()
        )

    if "release_year" in df.columns:

        df["release_year"] = pd.to_numeric(
            df["release_year"],
            errors="coerce"
        ).astype("Int64")

    return df


# ==========================================
# 11. TRANSFORM DURATION COLUMN
# ==========================================

def transform_duration(df):

    if "duration" in df.columns:

        duration = df["duration"].astype("string")

        df["duration_value"] = pd.to_numeric(
            duration.str.extract(r"(\d+)")[0],
            errors="coerce"
        )

        df["duration_unit"] = (
            duration.str.extract(r"([A-Za-z]+)$")[0]
            .str.lower()
        )

    return df


# ==========================================
# 12. FINAL DATA QUALITY CHECK
# ==========================================

def final_quality_check(df):

    print("\n----- FINAL DATA QUALITY -----")

    print("Final dataset shape:", df.shape)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nDuplicate records after cleaning:")
    print(df.duplicated().sum())

    missing_after = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    missing_after.to_csv(
        OUTPUT_DIR / "missing_values_after.csv"
    )

    return df


# ==========================================
# 13. SAVE CLEANED DATASET
# ==========================================

def save_cleaned_dataset(df):

    df.to_csv(
        CLEANED_PATH,
        index=False
    )

    print("\nCleaned dataset saved at:")
    print(CLEANED_PATH)


# ==========================================
# 14. GENERATE CLEANING SUMMARY
# ==========================================

def generate_summary(original_df, cleaned_df):

    summary = f"""
NETFLIX DATA CLEANING SUMMARY
================================

Original Rows: {len(original_df)}
Original Columns: {len(original_df.columns)}

Cleaned Rows: {len(cleaned_df)}
Cleaned Columns: {len(cleaned_df.columns)}

Duplicate Rows Removed:
{len(original_df) - len(cleaned_df)}

Missing Values Before Cleaning:
{original_df.isnull().sum().sum()}

Missing Values After Cleaning:
{cleaned_df.isnull().sum().sum()}
"""

    summary_path = OUTPUT_DIR / "cleaning_summary.txt"

    summary_path.write_text(
        summary,
        encoding="utf-8"
    )

    print("\nCleaning summary generated!")


# ==========================================
# 15. MAIN FUNCTION
# ==========================================

def main():

    # Load dataset
    original_df = load_dataset()

    # Inspect dataset
    inspect_dataset(original_df)

    # Check missing values
    analyze_missing_values(original_df)

    # Check duplicate records
    analyze_duplicates(original_df)

    # Standardize column names
    df = standardize_columns(original_df.copy())

    # Remove duplicate records
    df = remove_duplicates(df)

    # Clean categorical and text columns
    df = clean_text_columns(df)

    # Handle missing values
    df = handle_missing_values(df)

    # Transform date columns
    df = transform_date_columns(df)

    # Transform duration
    df = transform_duration(df)

    # Final quality check
    df = final_quality_check(df)

    # Save cleaned dataset
    save_cleaned_dataset(df)

    # Generate summary
    generate_summary(original_df, df)

    print("\n================================")
    print("TASK 1 COMPLETED SUCCESSFULLY!")
    print("================================")


if __name__ == "__main__":
    main()
