
from pathlib import Path
import pandas as pd


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# ==========================================
# 3. ANALYZE DATASET STRUCTURE
# ==========================================

def analyze_dataset(df):

    print("\n----- DATASET STRUCTURE -----")

    print("Number of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 5 records:")
    print(df.head())

    print("\nStatistical summary:")
    print(df.describe(include="all").T)

    summary = pd.DataFrame({
        "Metric": [
            "Total Records",
            "Total Columns",
            "Total Movies",
            "Total TV Shows",
            "Missing Values",
            "Duplicate Records"
        ],
        "Value": [
            len(df),
            len(df.columns),
            (df["type"] == "Movie").sum()
                if "type" in df.columns else 0,
            (df["type"] == "TV Show").sum()
                if "type" in df.columns else 0,
            df.isnull().sum().sum(),
            df.duplicated().sum()
        ]
    })

    summary.to_csv(
        OUTPUT_DIR / "eda_summary.csv",
        index=False
    )

    return summary


# ==========================================
# 4. CONTENT TYPE DISTRIBUTION
# ==========================================

def analyze_content_type(df):

    if "type" not in df.columns:
        print("Type column not found.")
        return pd.DataFrame()

    content_distribution = (
        df["type"]
        .value_counts()
        .reset_index()
    )

    content_distribution.columns = [
        "Content_Type",
        "Count"
    ]

    content_distribution["Percentage"] = (
        content_distribution["Count"]
        / len(df) * 100
    ).round(2)

    print("\n----- CONTENT TYPE DISTRIBUTION -----")
    print(content_distribution)

    content_distribution.to_csv(
        OUTPUT_DIR / "content_type_distribution.csv",
        index=False
    )

    return content_distribution


# ==========================================
# 5. TOP COUNTRIES
# ==========================================

def analyze_countries(df):

    if "country" not in df.columns:
        print("Country column not found.")
        return pd.DataFrame()

    countries = (
        df["country"]
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )

    countries = countries[
        (countries != "")
        & (countries.str.lower() != "unknown")
    ]

    top_countries = (
        countries.value_counts()
        .head(10)
        .reset_index()
    )

    top_countries.columns = [
        "Country",
        "Content_Count"
    ]

    print("\n----- TOP 10 COUNTRIES -----")
    print(top_countries)

    top_countries.to_csv(
        OUTPUT_DIR / "top_countries.csv",
        index=False
    )

    return top_countries


# ==========================================
# 6. TOP CATEGORIES
# ==========================================

def analyze_categories(df):

    if "listed_in" not in df.columns:
        print("Category column not found.")
        return pd.DataFrame()

    categories = (
        df["listed_in"]
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )

    categories = categories[
        (categories != "")
        & (categories.str.lower() != "unknown")
    ]

    top_categories = (
        categories.value_counts()
        .head(10)
        .reset_index()
    )

    top_categories.columns = [
        "Category",
        "Content_Count"
    ]

    print("\n----- TOP 10 CATEGORIES -----")
    print(top_categories)

    top_categories.to_csv(
        OUTPUT_DIR / "top_categories.csv",
        index=False
    )

    return top_categories


# ==========================================
# 7. YEARLY CONTENT ANALYSIS
# ==========================================

def analyze_yearly_trends(df):

    if "release_year" not in df.columns:
        print("Release year column not found.")
        return pd.DataFrame()

    yearly_data = (
        df["release_year"]
        .dropna()
        .value_counts()
        .sort_index()
        .reset_index()
    )

    yearly_data.columns = [
        "Release_Year",
        "Content_Count"
    ]

    print("\n----- YEARLY CONTENT TRENDS -----")
    print(yearly_data.tail(10))

    yearly_data.to_csv(
        OUTPUT_DIR / "yearly_content_trends.csv",
        index=False
    )

    return yearly_data


# ==========================================
# 8. GENERATE EDA FINDINGS
# ==========================================

def generate_eda_findings(
    df,
    content_distribution,
    top_countries,
    top_categories,
    yearly_data
):

    findings = []

    findings.append("NETFLIX EXPLORATORY DATA ANALYSIS")
    findings.append("=" * 45)

    findings.append(f"\nTotal records: {len(df)}")
    findings.append(f"Total columns: {len(df.columns)}")

    if not content_distribution.empty:

        most_common = content_distribution.iloc[0]

        findings.append(
            f"\nMost common content type: "
            f"{most_common['Content_Type']}"
        )

        findings.append(
            f"Count: {most_common['Count']}"
        )

    if not top_countries.empty:

        findings.append(
            f"\nTop country: {top_countries.iloc[0]['Country']}"
        )

    if not top_categories.empty:

        findings.append(
            f"Top category: {top_categories.iloc[0]['Category']}"
        )

    if not yearly_data.empty:

        latest_year = yearly_data.iloc[-1]

        findings.append(
            f"\nLatest release year in dataset: "
            f"{int(latest_year['Release_Year'])}"
        )

    findings.append(
        "\nNote: These findings are based on the available dataset."
    )

    report = "\n".join(findings)

    (OUTPUT_DIR / "eda_findings.txt").write_text(
        report,
        encoding="utf-8"
    )

    print("\n----- EDA FINDINGS -----")
    print(report)


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    df = load_data()

    analyze_dataset(df)

    content_distribution = analyze_content_type(df)

    top_countries = analyze_countries(df)

    top_categories = analyze_categories(df)

    yearly_data = analyze_yearly_trends(df)

    generate_eda_findings(
        df,
        content_distribution,
        top_countries,
        top_categories,
        yearly_data
    )

    print("\n================================")
    print("EDA ANALYSIS COMPLETED!")
    print("================================")


if __name__ == "__main__":
    main()
