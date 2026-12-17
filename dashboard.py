
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Netflix Business Insights",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"
ORIGINAL_DATA_PATH = BASE_DIR / "data" / "netflix_titles.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
TASK5_DIR = OUTPUT_DIR / "task5_classification"

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "task5_classification"
    / "classification_model.pkl"
)

FORECAST_PATH = OUTPUT_DIR / "future_trend_predictions.csv"

EVALUATION_PATH = (
    TASK5_DIR / "classification_model_comparison.csv"
)

CONFUSION_MATRIX_PATH = (
    TASK5_DIR / "classification_confusion_matrix.png"
)

REPORT_PATH = TASK5_DIR / "classification_report.txt"


# ==================================================
# 2. REQUIRED COLUMNS
# ==================================================

REQUIRED_COLUMNS = [
    "title",
    "type",
    "release_year",
    "country",
    "listed_in",
    "rating"
]

CATEGORICAL_COLUMNS = [
    "title",
    "type",
    "country",
    "listed_in",
    "rating"
]


# ==================================================
# 3. CUSTOM CSS
# ==================================================

def load_css():

    css_path = BASE_DIR / "style.css"

    if css_path.exists():

        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


load_css()


# ==================================================
# 4. LOAD DEFAULT DATASET
# ==================================================

@st.cache_data
def load_data():

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    if ORIGINAL_DATA_PATH.exists():
        return pd.read_csv(ORIGINAL_DATA_PATH)

    return pd.DataFrame()


@st.cache_resource
def load_classification_model():

    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    return None


# ==================================================
# 5. DATA VALIDATION AND PREPROCESSING
# ==================================================

def validate_and_clean_data(raw_data):

    data = raw_data.copy()

    # ----------------------------------------------
    # Step 1: Check empty dataset
    # ----------------------------------------------

    if data.empty:
        raise ValueError("Uploaded dataset is empty.")

    # ----------------------------------------------
    # Step 2: Normalize column names
    # ----------------------------------------------

    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    # ----------------------------------------------
    # Step 3: Check duplicate column names
    # ----------------------------------------------

    duplicate_columns = (
        data.columns[data.columns.duplicated()].tolist()
    )

    if duplicate_columns:

        raise ValueError(
            f"Duplicate column names found: {duplicate_columns}"
        )

    # ----------------------------------------------
    # Step 4: Check required columns
    # ----------------------------------------------

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # ----------------------------------------------
    # Step 5: Remove completely empty rows
    # ----------------------------------------------

    empty_rows = int(data.isna().all(axis=1).sum())

    data = data.dropna(how="all").copy()

    # ----------------------------------------------
    # Step 6: Remove duplicate rows
    # ----------------------------------------------

    duplicate_rows = int(data.duplicated().sum())

    data = data.drop_duplicates().copy()

    # ----------------------------------------------
    # Step 7: Handle missing categorical values
    # ----------------------------------------------

    missing_before = int(data.isna().sum().sum())

    for col in CATEGORICAL_COLUMNS:

        data[col] = (
            data[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

    # ----------------------------------------------
    # Step 8: Standardize content type
    # ----------------------------------------------

    data["type"] = data["type"].str.strip().str.title()

    # ----------------------------------------------
    # Step 9: Convert release year
    # ----------------------------------------------

    data["release_year"] = pd.to_numeric(
        data["release_year"],
        errors="coerce"
    )

    invalid_years = int(data["release_year"].isna().sum())

    # Missing years remain missing in the dataset.
    # They are not artificially filled with a median.

    # ----------------------------------------------
    # Step 10: Handle optional columns
    # ----------------------------------------------

    if "director" not in data.columns:
        data["director"] = "Unknown"

    if "duration" not in data.columns:
        data["duration"] = "Unknown"

    if "date_added" not in data.columns:
        data["date_added"] = pd.NA

    # ----------------------------------------------
    # Step 11: Create added_year
    # ----------------------------------------------

    if "added_year" not in data.columns:

        data["added_year"] = pd.to_datetime(
            data["date_added"],
            errors="coerce"
        ).dt.year

    else:

        data["added_year"] = pd.to_numeric(
            data["added_year"],
            errors="coerce"
        )

    # ----------------------------------------------
    # Step 12: Cleaning summary
    # ----------------------------------------------

    summary = {
        "Original Rows": len(raw_data),
        "Empty Rows Removed": empty_rows,
        "Duplicate Rows Removed": duplicate_rows,
        "Rows After Cleaning": len(data),
        "Missing Values Before Cleaning": missing_before,
        "Invalid or Missing Release Years": invalid_years,
        "Remaining Missing Values": int(data.isna().sum().sum())
    }

    return data.reset_index(drop=True), summary


# ==================================================
# 6. DATASET UPLOAD AND SELECTION
# ==================================================

st.sidebar.title("🎬 Netflix Analytics")

st.sidebar.caption("Business Intelligence Dashboard")

st.sidebar.divider()

st.sidebar.subheader("Dataset Selection")

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload CSV Dataset",
    type=["csv"],
    help="Upload a Netflix-compatible CSV dataset."
)

if uploaded_file is not None:

    try:

        raw_uploaded_df = pd.read_csv(uploaded_file)

        df, cleaning_summary = validate_and_clean_data(
            raw_uploaded_df
        )

        dataset_source = "Uploaded Dataset"

        st.sidebar.success(
            "Dataset uploaded and validated successfully!"
        )

    except Exception as error:

        st.sidebar.error(
            f"Dataset validation failed: {error}"
        )

        st.stop()

else:

    default_df = load_data()

    if default_df.empty:

        st.error(
            "Default dataset not found. "
            "Please upload a valid CSV dataset."
        )

        st.stop()

    try:

        df, cleaning_summary = validate_and_clean_data(
            default_df
        )

        dataset_source = "Default Project Dataset"

        st.sidebar.info(
            "Using default Netflix dataset."
        )

    except Exception as error:

        st.error(
            f"Default dataset validation failed: {error}"
        )

        st.stop()


# ==================================================
# 7. SIDEBAR NAVIGATION
# ==================================================

pages = [
    "Overview",
    "Content Analytics",
    "Recommendations",
    "ML Predictions",
    "Model Evaluation",
    "Future Forecast",
    "Data Quality",
    "Business Insights"
]

selected_page = st.sidebar.radio(
    "Navigation",
    pages
)

st.sidebar.divider()

st.sidebar.caption(
    f"Source: {dataset_source}"
)

st.sidebar.success("Dashboard Running Locally")


# ==================================================
# 8. SIDEBAR FILTERS
# ==================================================

st.sidebar.subheader("Data Filters")

filtered_df = df.copy()

types = sorted(
    filtered_df["type"].dropna().unique().tolist()
)

selected_types = st.sidebar.multiselect(
    "Content Type",
    types,
    default=types
)

filtered_df = filtered_df[
    filtered_df["type"].isin(selected_types)
].copy()


valid_years = (
    filtered_df["release_year"]
    .dropna()
)

if not valid_years.empty:

    min_year = int(valid_years.min())
    max_year = int(valid_years.max())

    if min_year < max_year:

        year_range = st.sidebar.slider(
            "Release Year",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year)
        )

        filtered_df = filtered_df[
            filtered_df["release_year"].between(
                year_range[0],
                year_range[1]
            )
            | filtered_df["release_year"].isna()
        ].copy()


country_options = sorted(
    filtered_df["country"].dropna().unique().tolist()
)

selected_countries = st.sidebar.multiselect(
    "Country",
    country_options
)

if selected_countries:

    filtered_df = filtered_df[
        filtered_df["country"].isin(selected_countries)
    ].copy()


# ==================================================
# 9. HELPER FUNCTIONS
# ==================================================

def section_title(title, subtitle=None):

    st.markdown(f"## {title}")

    if subtitle:
        st.caption(subtitle)


def create_recommendations(data, selected_title, n=10):

    required = ["title", "type", "listed_in"]

    if not all(col in data.columns for col in required):
        return pd.DataFrame()

    working = data.copy().reset_index(drop=True)

    for col in ["director", "country", "rating", "duration"]:

        if col not in working.columns:
            working[col] = "Unknown"

    working["combined_features"] = (
        working["type"].fillna("").astype(str) + " " +
        working["director"].fillna("").astype(str) + " " +
        working["country"].fillna("").astype(str) + " " +
        working["listed_in"].fillna("").astype(str) + " " +
        working["rating"].fillna("").astype(str) + " " +
        working["duration"].fillna("").astype(str)
    )

    matches = working.index[
        working["title"].astype(str) == selected_title
    ].tolist()

    if not matches:
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000
    )

    matrix = vectorizer.fit_transform(
        working["combined_features"]
    )

    selected_index = matches[0]

    scores = cosine_similarity(
        matrix[selected_index],
        matrix
    ).flatten()

    working["similarity_score"] = scores

    recommendations = (
        working.drop(index=selected_index)
        .sort_values(
            "similarity_score",
            ascending=False
        )
        .head(n)
    )

    return recommendations


# ==================================================
# 10. OVERVIEW
# ==================================================

if selected_page == "Overview":

    st.title("🎬 Netflix Business Insights Dashboard")

    st.markdown(
        "Explore Netflix content distribution, trends, "
        "recommendations and machine learning insights."
    )

    total_content = len(filtered_df)

    movies = int(
        filtered_df["type"].eq("Movie").sum()
    )

    tv_shows = int(
        filtered_df["type"].eq("Tv Show").sum()
    )

    unique_countries = filtered_df["country"].nunique()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Titles", f"{total_content:,}")
    col2.metric("Movies", f"{movies:,}")
    col3.metric("TV Shows", f"{tv_shows:,}")
    col4.metric("Countries", f"{unique_countries:,}")

    st.divider()

    left, right = st.columns(2)

    with left:

        section_title("Content Distribution")

        type_counts = (
            filtered_df["type"]
            .value_counts()
            .rename_axis("Content Type")
            .reset_index(name="Count")
        )

        fig = px.pie(
            type_counts,
            names="Content Type",
            values="Count",
            hole=0.55,
            title="Movies vs TV Shows"
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        section_title("Yearly Content Distribution")

        yearly = (
            filtered_df.dropna(subset=["release_year"])
            .groupby("release_year")
            .size()
            .reset_index(name="Count")
        )

        fig = px.line(
            yearly,
            x="release_year",
            y="Count",
            markers=True,
            title="Content by Release Year"
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    section_title("Top Countries")

    country_data = (
        filtered_df["country"]
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
        .rename_axis("Country")
        .reset_index(name="Titles")
    )

    fig = px.bar(
        country_data,
        x="Titles",
        y="Country",
        orientation="h",
        title="Top 10 Countries"
    )

    st.plotly_chart(fig, width="stretch")


# ==================================================
# 11. CONTENT ANALYTICS
# ==================================================

elif selected_page == "Content Analytics":

    st.title("📊 Content Analytics")

    col1, col2 = st.columns(2)

    with col1:

        section_title("Top Genres")

        genre_data = (
            filtered_df["listed_in"]
            .str.split(",")
            .explode()
            .str.strip()
            .value_counts()
            .head(10)
            .rename_axis("Genre")
            .reset_index(name="Count")
        )

        fig = px.bar(
            genre_data,
            x="Count",
            y="Genre",
            orientation="h",
            title="Top 10 Genres"
        )

        st.plotly_chart(fig, width="stretch")

    with col2:

        section_title("Ratings Distribution")

        rating_data = (
            filtered_df["rating"]
            .value_counts()
            .rename_axis("Rating")
            .reset_index(name="Count")
        )

        fig = px.bar(
            rating_data,
            x="Rating",
            y="Count",
            title="Content Ratings"
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    section_title("Release Year Analysis")

    yearly_data = (
        filtered_df.dropna(subset=["release_year"])
        .groupby(["release_year", "type"])
        .size()
        .reset_index(name="Count")
    )

    fig = px.area(
        yearly_data,
        x="release_year",
        y="Count",
        color="type",
        title="Release Year Trend by Content Type"
    )

    st.plotly_chart(fig, width="stretch")

    section_title("Dataset Preview")

    st.dataframe(
        filtered_df.head(100),
        width="stretch"
    )


# ==================================================
# 12. RECOMMENDATION SYSTEM
# ==================================================

elif selected_page == "Recommendations":

    st.title("🎯 Netflix Recommendation System")

    st.write(
        "Find similar movies and TV shows using "
        "content-based filtering and TF-IDF similarity."
    )

    titles = sorted(
        filtered_df["title"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if not titles:

        st.warning("No titles available.")

    else:

        selected_title = st.selectbox(
            "Select a Netflix Title",
            titles
        )

        number = st.slider(
            "Number of Recommendations",
            min_value=5,
            max_value=20,
            value=10
        )

        if st.button("Get Recommendations"):

            with st.spinner("Finding similar titles..."):

                results = create_recommendations(
                    filtered_df,
                    selected_title,
                    number
                )

            if results.empty:

                st.warning("No recommendations found.")

            else:

                st.success("Recommendations generated.")

                display_cols = [
                    col for col in [
                        "title",
                        "type",
                        "director",
                        "country",
                        "rating",
                        "listed_in",
                        "similarity_score"
                    ]
                    if col in results.columns
                ]

                st.dataframe(
                    results[display_cols],
                    width="stretch"
                )


# ==================================================
# 13. ML PREDICTIONS
# ==================================================

elif selected_page == "ML Predictions":

    st.title("🤖 Machine Learning Classification")

    st.write(
        "Predict whether a Netflix title is a Movie "
        "or a TV Show using the trained classification model."
    )

    bundle = load_classification_model()

    if bundle is None:

        st.error(
            "Classification model not found. "
            "Run src/classification.py first."
        )

    else:

        model = bundle["model"]
        features = bundle["features"]

        supported_features = {
            "release_year",
            "added_year",
            "rating",
            "country",
            "listed_in"
        }

        if not set(features).issubset(supported_features):

            st.warning(
                "This model uses features that are not supported "
                "by the current prediction form."
            )

        else:

            st.subheader("Enter Content Information")

            with st.form("prediction_form"):

                release_year = st.number_input(
                    "Release Year",
                    min_value=1920,
                    max_value=2030,
                    value=2020
                )

                added_year = st.number_input(
                    "Added Year",
                    min_value=2008,
                    max_value=2030,
                    value=2020
                )

                rating_options = sorted(
                    df["rating"].dropna().unique().tolist()
                )

                country_options_ml = sorted(
                    df["country"].dropna().unique().tolist()
                )

                genre_options = sorted(
                    df["listed_in"].dropna().unique().tolist()
                )

                rating = st.selectbox(
                    "Rating",
                    rating_options
                )

                country = st.selectbox(
                    "Country",
                    country_options_ml
                )

                genre = st.selectbox(
                    "Genre",
                    genre_options
                )

                submitted = st.form_submit_button(
                    "Predict Content Type"
                )

            if submitted:

                input_values = {
                    "release_year": release_year,
                    "added_year": added_year,
                    "rating": rating,
                    "country": country,
                    "listed_in": genre
                }

                input_df = pd.DataFrame(
                    [{
                        feature: input_values.get(feature)
                        for feature in features
                    }]
                )

                try:

                    prediction = model.predict(input_df)[0]

                    st.success(
                        f"Predicted Content Type: {prediction}"
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )


# ==================================================
# 14. MODEL EVALUATION
# ==================================================

elif selected_page == "Model Evaluation":

    st.title("📈 Model Evaluation")

    if EVALUATION_PATH.exists():

        evaluation = pd.read_csv(EVALUATION_PATH)

        st.subheader("Classification Model Comparison")

        st.dataframe(
            evaluation,
            width="stretch"
        )

        numeric_cols = [
            col for col in evaluation.columns
            if col.lower() in [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "f1"
            ]
        ]

        model_col = next(
            (
                col for col in evaluation.columns
                if col.lower() in ["model", "model_name"]
            ),
            None
        )

        if model_col and numeric_cols:

            metric = st.selectbox(
                "Select Evaluation Metric",
                numeric_cols
            )

            fig = px.bar(
                evaluation,
                x=model_col,
                y=metric,
                title=f"Model Comparison - {metric}"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

    else:

        st.warning("Model comparison CSV not found.")

    st.divider()

    if CONFUSION_MATRIX_PATH.exists():

        st.subheader("Confusion Matrix")

        st.image(
            str(CONFUSION_MATRIX_PATH),
            width="stretch"
        )

    if REPORT_PATH.exists():

        st.subheader("Classification Report")

        st.text(
            REPORT_PATH.read_text(encoding="utf-8")
        )


# ==================================================
# 15. FUTURE TREND FORECAST
# ==================================================

elif selected_page == "Future Forecast":

    st.title("🔮 Future Content Trend Forecast")

    st.info(
        "Forecasts are exploratory estimates based on historical "
        "Netflix title release data. They are not actual Netflix plans."
    )

    if FORECAST_PATH.exists():

        forecast = pd.read_csv(FORECAST_PATH)

        st.subheader("Future Predictions")

        st.dataframe(
            forecast,
            width="stretch"
        )

        year_col = next(
            (
                col for col in forecast.columns
                if col.lower() in [
                    "year",
                    "release_year"
                ]
            ),
            None
        )

        prediction_col = next(
            (
                col for col in forecast.columns
                if col.lower() in [
                    "predicted_content",
                    "predicted_content_count",
                    "predicted_count",
                    "prediction",
                    "predicted"
                ]
            ),
            None
        )

        if year_col and prediction_col:

            fig = px.line(
                forecast,
                x=year_col,
                y=prediction_col,
                markers=True,
                title="Future Content Trend Prediction"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        else:

            st.warning(
                "Could not identify forecast columns. "
                "Please check the CSV column names."
            )

    else:

        st.warning(
            "Forecast file not found. Run src/prediction.py first."
        )


# ==================================================
# 16. DATA QUALITY
# ==================================================

elif selected_page == "Data Quality":

    st.title("🧹 Data Quality & Cleaning")

    st.write(
        "Dataset validation, duplicate removal "
        "and missing value analysis."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Rows",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Columns",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        int(df.isna().sum().sum())
    )

    col4.metric(
        "Duplicate Rows",
        int(df.duplicated().sum())
    )

    st.divider()

    section_title("Cleaning Summary")

    summary_df = pd.DataFrame(
        list(cleaning_summary.items()),
        columns=["Cleaning Operation", "Result"]
    )

    st.dataframe(
        summary_df,
        width="stretch"
    )

    st.divider()

    section_title("Missing Values by Column")

    missing_df = (
        df.isnull()
        .sum()
        .rename_axis("Column")
        .reset_index(name="Missing Values")
    )

    fig = px.bar(
        missing_df,
        x="Column",
        y="Missing Values",
        title="Missing Values Distribution"
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    section_title("Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(
        info_df,
        width="stretch"
    )

    st.divider()

    section_title("Cleaned Dataset Preview")

    st.dataframe(
        df.head(100),
        width="stretch"
    )

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Cleaned Dataset",
        data=csv_data,
        file_name="netflix_cleaned_upload.csv",
        mime="text/csv"
    )


# ==================================================
# 17. BUSINESS INSIGHTS
# ==================================================

elif selected_page == "Business Insights":

    st.title("💡 Business Insights & Recommendations")

    st.write(
        "Business observations derived from the Netflix "
        "titles dataset."
    )

    type_counts = filtered_df["type"].value_counts()

    if not type_counts.empty:

        dominant_type = type_counts.idxmax()

        dominant_count = int(type_counts.max())

        st.subheader("1. Content Distribution")

        st.write(
            f"{dominant_type} is the dominant content type "
            f"with {dominant_count:,} titles in the filtered dataset."
        )

    genres = (
        filtered_df["listed_in"]
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
    )

    if not genres.empty:

        st.subheader("2. Popular Genres")

        st.write(
            f"{genres.index[0]} is the most frequently listed genre "
            f"with {int(genres.iloc[0]):,} occurrences."
        )

    countries = (
        filtered_df["country"]
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
    )

    if not countries.empty:

        st.subheader("3. Country Distribution")

        st.write(
            f"{countries.index[0]} has the highest number "
            "of country entries in the filtered dataset."
        )

    st.divider()

    st.subheader("Business Recommendations")

    st.markdown("""
    - **Content Strategy:** Analyze popular content categories
      before planning future content investments.

    - **Regional Strategy:** Study country-wise content distribution
      to identify markets with lower representation.

    - **Genre Strategy:** Monitor popular genres to understand
      content catalogue patterns.

    - **Content Mix:** Compare Movies and TV Shows to understand
      the balance of the available catalogue.

    - **Data-Driven Planning:** Use historical trends as one input
      for content planning, not as a guaranteed forecast.
    """)

    st.warning(
        "Dataset limitation: This dataset does not contain revenue, "
        "subscription, watch-time or customer engagement information. "
        "Business insights are based on content metadata."
    )


# ==================================================
# 18. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Netflix Business Insights Dashboard |
        Data Science & Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
