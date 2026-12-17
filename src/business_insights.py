
"""
Project: Netflix Business Insights Dashboard
Task 6: Business Insights Generation

Purpose:
1. Analyze Netflix content distribution.
2. Identify popular countries and genres.
3. Analyze content release trends.
4. Generate data-driven business insights.
5. Create practical business recommendations.
6. Save a professional text report.
"""

# --------------------------------------------------
# 1. IMPORT LIBRARIES
# --------------------------------------------------

from pathlib import Path
import pandas as pd
from datetime import datetime


# --------------------------------------------------
# 2. DEFINE PROJECT PATHS
# --------------------------------------------------

# Get the main project directory.
BASE_DIR = Path(__file__).resolve().parent.parent

# Location of the cleaned Netflix dataset.
DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"

# Separate folder for Task 6 outputs.
OUTPUT_DIR = BASE_DIR / "outputs" / "task6_business_dashboard"

# Create the output folder if it does not exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Report file location.
REPORT_PATH = OUTPUT_DIR / "business_insights_report.txt"


# --------------------------------------------------
# 3. LOAD CLEANED DATASET
# --------------------------------------------------

def load_data():

    # Read the cleaned Netflix dataset.
    df = pd.read_csv(DATA_PATH)

    print("Netflix dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 4. ANALYZE CONTENT DISTRIBUTION
# --------------------------------------------------

def analyze_content_distribution(df):

    # Count Movies and TV Shows.
    content_counts = df["type"].value_counts()

    # Calculate total number of titles.
    total_titles = len(df)

    # Calculate the number of Movies.
    total_movies = int(content_counts.get("Movie", 0))

    # Calculate the number of TV Shows.
    total_tv_shows = int(content_counts.get("TV Show", 0))

    # Calculate percentages safely.
    movie_percentage = (
        total_movies / total_titles * 100
        if total_titles > 0 else 0
    )

    tv_show_percentage = (
        total_tv_shows / total_titles * 100
        if total_titles > 0 else 0
    )

    return {
        "total_titles": total_titles,
        "total_movies": total_movies,
        "total_tv_shows": total_tv_shows,
        "movie_percentage": movie_percentage,
        "tv_show_percentage": tv_show_percentage
    }


# --------------------------------------------------
# 5. ANALYZE TOP COUNTRIES
# --------------------------------------------------

def analyze_countries(df):

    # Remove missing country values.
    country_data = df["country"].dropna()

    # Split multiple countries listed in one cell.
    country_data = country_data.str.split(",")

    # Convert country lists into individual rows.
    country_data = country_data.explode()

    # Remove unnecessary spaces.
    country_data = country_data.str.strip()

    # Remove empty country names.
    country_data = country_data[country_data != ""]

    # Count titles for each country.
    top_countries = (
        country_data.value_counts()
        .head(10)
        .rename_axis("Country")
        .reset_index(name="Title Count")
    )

    return top_countries


# --------------------------------------------------
# 6. ANALYZE TOP GENRES
# --------------------------------------------------

def analyze_genres(df):

    # Remove missing genre values.
    genre_data = df["listed_in"].dropna()

    # Split multiple genres into individual values.
    genre_data = genre_data.str.split(",")

    # Convert genre lists into individual rows.
    genre_data = genre_data.explode()

    # Remove unnecessary spaces.
    genre_data = genre_data.str.strip()

    # Remove empty genre names.
    genre_data = genre_data[genre_data != ""]

    # Count the titles belonging to each genre.
    top_genres = (
        genre_data.value_counts()
        .head(10)
        .rename_axis("Genre")
        .reset_index(name="Title Count")
    )

    return top_genres


# --------------------------------------------------
# 7. ANALYZE RELEASE YEAR TRENDS
# --------------------------------------------------

def analyze_release_trends(df):

    # Convert release_year into numeric values.
    years = pd.to_numeric(
        df["release_year"],
        errors="coerce"
    )

    # Remove missing release years.
    years = years.dropna()

    # Count titles released in each year.
    yearly_trends = (
        years.astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("Release Year")
        .reset_index(name="Title Count")
    )

    # Identify the year with the highest number of titles.
    if not yearly_trends.empty:

        peak_row = yearly_trends.loc[
            yearly_trends["Title Count"].idxmax()
        ]

        peak_year = int(peak_row["Release Year"])
        peak_count = int(peak_row["Title Count"])

    else:

        peak_year = None
        peak_count = 0

    return yearly_trends, peak_year, peak_count


# --------------------------------------------------
# 8. GENERATE BUSINESS INSIGHTS
# --------------------------------------------------

def generate_business_insights(
    distribution,
    top_countries,
    top_genres,
    peak_year,
    peak_count
):

    insights = []

    # Insight 1: Content type distribution.
    if distribution["movie_percentage"] > distribution["tv_show_percentage"]:

        insights.append(
            "Movies represent a larger share of the available "
            "Netflix content than TV Shows."
        )

    elif distribution["tv_show_percentage"] > distribution["movie_percentage"]:

        insights.append(
            "TV Shows represent a larger share of the available "
            "Netflix content than Movies."
        )

    else:

        insights.append(
            "Movies and TV Shows have an equal share "
            "in the available content."
        )

    # Insight 2: Leading country.
    if not top_countries.empty:

        leading_country = top_countries.iloc[0]["Country"]

        insights.append(
            f"{leading_country} is the leading country "
            "by title count in this dataset."
        )

    # Insight 3: Leading genre.
    if not top_genres.empty:

        leading_genre = top_genres.iloc[0]["Genre"]

        insights.append(
            f"{leading_genre} is the most frequently listed genre."
        )

    # Insight 4: Peak release year.
    if peak_year is not None:

        insights.append(
            f"The highest number of titles in the dataset "
            f"was released in {peak_year}, with {peak_count} titles."
        )

    return insights


# --------------------------------------------------
# 9. GENERATE BUSINESS RECOMMENDATIONS
# --------------------------------------------------

def generate_recommendations(
    distribution,
    top_countries,
    top_genres
):

    recommendations = []

    # Recommendation 1: Content portfolio.
    if distribution["movie_percentage"] > distribution["tv_show_percentage"]:

        recommendations.append(
            "Review the current Movie-heavy content mix and "
            "evaluate whether additional TV Show content "
            "could diversify the portfolio."
        )

    else:

        recommendations.append(
            "Review the current TV Show content mix and "
            "evaluate whether additional Movie content "
            "could diversify the portfolio."
        )

    # Recommendation 2: Country-level analysis.
    if not top_countries.empty:

        country = top_countries.iloc[0]["Country"]

        recommendations.append(
            f"Study the content portfolio of {country} "
            "to understand its contribution and identify "
            "potential regional content opportunities."
        )

    # Recommendation 3: Genre-level analysis.
    if not top_genres.empty:

        genre = top_genres.iloc[0]["Genre"]

        recommendations.append(
            f"Study audience demand for {genre} content "
            "before making further investment decisions."
        )

    # Recommendation 4: Historical trends.
    recommendations.append(
        "Monitor yearly release trends and combine them "
        "with audience engagement data before planning "
        "future content acquisition."
    )

    return recommendations


# --------------------------------------------------
# 10. SAVE BUSINESS INSIGHTS REPORT
# --------------------------------------------------

def save_business_report(
    distribution,
    top_countries,
    top_genres,
    yearly_trends,
    insights,
    recommendations
):

    # Open the report file in write mode.
    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("NETFLIX BUSINESS INSIGHTS REPORT\n")
        file.write("=" * 55 + "\n\n")

        file.write(
            f"Report Generated: {datetime.now()}\n\n"
        )

        # Content distribution section.
        file.write("1. CONTENT DISTRIBUTION\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"Total Titles: {distribution['total_titles']}\n"
        )

        file.write(
            f"Movies: {distribution['total_movies']}\n"
        )

        file.write(
            f"TV Shows: {distribution['total_tv_shows']}\n"
        )

        file.write(
            f"Movie Percentage: "
            f"{distribution['movie_percentage']:.2f}%\n"
        )

        file.write(
            f"TV Show Percentage: "
            f"{distribution['tv_show_percentage']:.2f}%\n\n"
        )

        # Top countries section.
        file.write("2. TOP 10 COUNTRIES\n")
        file.write("-" * 35 + "\n")

        file.write(
            top_countries.to_string(index=False)
        )

        file.write("\n\n")

        # Top genres section.
        file.write("3. TOP 10 GENRES\n")
        file.write("-" * 35 + "\n")

        file.write(
            top_genres.to_string(index=False)
        )

        file.write("\n\n")

        # Yearly trends section.
        file.write("4. YEARLY RELEASE TRENDS\n")
        file.write("-" * 35 + "\n")

        if not yearly_trends.empty:

            file.write(
                yearly_trends.to_string(index=False)
            )

        else:

            file.write("No valid release-year data available.")

        file.write("\n\n")

        # Business insights section.
        file.write("5. KEY BUSINESS INSIGHTS\n")
        file.write("-" * 35 + "\n")

        for number, insight in enumerate(insights, start=1):

            file.write(f"{number}. {insight}\n")

        file.write("\n")

        # Business recommendations section.
        file.write("6. BUSINESS RECOMMENDATIONS\n")
        file.write("-" * 35 + "\n")

        for number, recommendation in enumerate(
            recommendations,
            start=1
        ):

            file.write(f"{number}. {recommendation}\n")

    print("\nBusiness report saved successfully!")
    print("Report path:", REPORT_PATH)


# --------------------------------------------------
# 11. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\n====================================")
    print("TASK 6: BUSINESS INSIGHTS ANALYSIS")
    print("====================================")

    # Step 1: Load cleaned dataset.
    df = load_data()

    # Step 2: Analyze Movie and TV Show distribution.
    distribution = analyze_content_distribution(df)

    # Step 3: Analyze top countries.
    top_countries = analyze_countries(df)

    # Step 4: Analyze top genres.
    top_genres = analyze_genres(df)

    # Step 5: Analyze release-year trends.
    yearly_trends, peak_year, peak_count = (
        analyze_release_trends(df)
    )

    # Step 6: Generate business insights.
    insights = generate_business_insights(
        distribution,
        top_countries,
        top_genres,
        peak_year,
        peak_count
    )

    # Step 7: Generate recommendations.
    recommendations = generate_recommendations(
        distribution,
        top_countries,
        top_genres
    )

    # Step 8: Save the business report.
    save_business_report(
        distribution,
        top_countries,
        top_genres,
        yearly_trends,
        insights,
        recommendations
    )

    # Display important insights in the terminal.
    print("\nKEY BUSINESS INSIGHTS")

    for insight in insights:
        print("-", insight)

    print("\nBUSINESS RECOMMENDATIONS")

    for recommendation in recommendations:
        print("-", recommendation)

    print("\nTASK 6 BUSINESS ANALYSIS COMPLETED!")


# --------------------------------------------------
# 12. EXECUTE MAIN FUNCTION
# --------------------------------------------------

if __name__ == "__main__":
    main()
