
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    return df


# ==========================================
# 3. CONTENT TYPE DISTRIBUTION
# ==========================================

def plot_content_type(df):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="type",
        hue="type",
        legend=False
    )

    plt.title("Netflix Content Distribution")
    plt.xlabel("Content Type")
    plt.ylabel("Number of Titles")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "content_type_distribution.png"
    )

    plt.close()


# ==========================================
# 4. TOP 10 COUNTRIES
# ==========================================

def plot_top_countries(df):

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

    top_countries = countries.value_counts().head(10)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=top_countries.values,
        y=top_countries.index
    )

    plt.title("Top 10 Countries by Netflix Titles")
    plt.xlabel("Number of Titles")
    plt.ylabel("Country")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "top_countries.png"
    )

    plt.close()


# ==========================================
# 5. TOP 10 CATEGORIES
# ==========================================

def plot_top_categories(df):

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

    top_categories = categories.value_counts().head(10)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=top_categories.values,
        y=top_categories.index
    )

    plt.title("Top 10 Netflix Categories")
    plt.xlabel("Number of Titles")
    plt.ylabel("Category")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "top_categories.png"
    )

    plt.close()


# ==========================================
# 6. RELEASE YEAR TREND
# ==========================================

def plot_release_year_trend(df):

    yearly_data = (
        df["release_year"]
        .dropna()
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        x=yearly_data.index,
        y=yearly_data.values
    )

    plt.title("Netflix Content by Release Year")
    plt.xlabel("Release Year")
    plt.ylabel("Number of Titles")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "release_year_trend.png"
    )

    plt.close()


# ==========================================
# 7. CONTENT TYPE PIE CHART
# ==========================================

def plot_content_pie(df):

    content_counts = df["type"].value_counts()

    plt.figure(figsize=(7, 7))

    plt.pie(
        content_counts.values,
        labels=content_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Movie vs TV Show Distribution")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "content_type_pie.png"
    )

    plt.close()


# ==========================================
# 8. MAIN FUNCTION
# ==========================================

def main():

    df = load_data()

    plot_content_type(df)

    plot_top_countries(df)

    plot_top_categories(df)

    plot_release_year_trend(df)

    plot_content_pie(df)

    print("\nAll EDA charts generated successfully!")

    print("Charts saved at:", CHART_DIR)


if __name__ == "__main__":
    main()
