
from pathlib import Path
import re
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "recommendation_model.pkl"


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nAvailable columns:")
    print(df.columns.tolist())

    required_columns = [
        "show_id",
        "title",
        "type",
        "director",
        "country",
        "listed_in",
        "rating",
        "duration",
        "release_year"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return df


# ==========================================
# 3. EXTRACT CONTENT FEATURES
# ==========================================

def extract_features(df):

    feature_columns = [
        "type",
        "director",
        "country",
        "listed_in",
        "rating",
        "duration"
    ]

    for column in feature_columns:

        df[column] = (
            df[column]
            .fillna("Unknown")
            .astype(str)
        )

    # Combine available Netflix content features
    df["content_features"] = (
        df["type"] + " " +
        df["director"] + " " +
        df["country"] + " " +
        df["listed_in"] + " " +
        df["rating"] + " " +
        df["duration"]
    )

    print("\nContent features extracted!")
    print("Features used:", feature_columns)

    return df


# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

def preprocess_text(text):

    text = text.lower()

    # Remove special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_content_features(df):

    df["content_features"] = (
        df["content_features"]
        .apply(preprocess_text)
    )

    print("Text preprocessing completed!")

    return df


# ==========================================
# 5. TF-IDF VECTORIZATION
# ==========================================

def create_tfidf_matrix(df):

    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2)
    )

    tfidf_matrix = tfidf.fit_transform(
        df["content_features"]
    )

    print("\nTF-IDF vectorization completed!")
    print("TF-IDF matrix shape:", tfidf_matrix.shape)

    return tfidf, tfidf_matrix


# ==========================================
# 6. SAVE MODEL
# ==========================================

def save_model(tfidf, tfidf_matrix, df):

    model_data = {
        "vectorizer": tfidf,
        "tfidf_matrix": tfidf_matrix,
        "titles": df["title"].tolist(),
        "show_ids": df["show_id"].tolist()
    }

    joblib.dump(model_data, MODEL_PATH)

    print("\nRecommendation model saved!")
    print("Model location:", MODEL_PATH)


# ==========================================
# 7. GENERATE RECOMMENDATIONS
# ==========================================

def recommend_titles(
    df,
    tfidf_matrix,
    selected_title,
    top_n=10
):

    matching_indices = df.index[
        df["title"].astype(str).str.casefold()
        == selected_title.strip().casefold()
    ].tolist()

    if not matching_indices:

        print("\nTitle not found in dataset!")

        return pd.DataFrame()

    selected_index = matching_indices[0]

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        tfidf_matrix[selected_index],
        tfidf_matrix
    ).flatten()

    # Exclude selected title
    similarity_scores[selected_index] = -1

    # Select top similar titles
    recommended_indices = (
        similarity_scores.argsort()[::-1][:top_n]
    )

    recommendations = df.iloc[
        recommended_indices
    ][
        [
            "show_id",
            "title",
            "type",
            "listed_in",
            "release_year"
        ]
    ].copy()

    recommendations["Similarity_Score"] = (
        similarity_scores[
            recommended_indices
        ].round(4)
    )

    recommendations.reset_index(
        drop=True,
        inplace=True
    )

    return recommendations


# ==========================================
# 8. EVALUATE RECOMMENDATIONS
# ==========================================

def evaluate_recommendations(recommendations):

    if recommendations.empty:
        print("No recommendations available.")
        return

    scores = recommendations["Similarity_Score"]

    evaluation = {
        "Number_of_Recommendations": len(recommendations),
        "Average_Similarity_Score": round(
            scores.mean(), 4
        ),
        "Minimum_Similarity_Score": round(
            scores.min(), 4
        ),
        "Maximum_Similarity_Score": round(
            scores.max(), 4
        )
    }

    print("\n----- RECOMMENDATION EVALUATION -----")

    for key, value in evaluation.items():
        print(f"{key}: {value}")

    pd.DataFrame([evaluation]).to_csv(
        OUTPUT_DIR / "recommendation_evaluation.csv",
        index=False
    )


# ==========================================
# 9. SAVE RECOMMENDATIONS
# ==========================================

def save_recommendations(recommendations):

    if recommendations.empty:
        return

    output_path = OUTPUT_DIR / "recommendations.csv"

    recommendations.to_csv(
        output_path,
        index=False
    )

    print("\nRecommendations saved!")
    print("Location:", output_path)


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    # Load cleaned dataset
    df = load_data()

    # Extract content features
    df = extract_features(df)

    # Text preprocessing
    df = clean_content_features(df)

    # TF-IDF vectorization
    tfidf, tfidf_matrix = create_tfidf_matrix(df)

    # Save model
    save_model(tfidf, tfidf_matrix, df)

    # Take user input
    selected_title = input(
        "\nEnter a Netflix title for recommendations: "
    )

    # Generate recommendations
    recommendations = recommend_titles(
        df,
        tfidf_matrix,
        selected_title,
        top_n=10
    )

    if not recommendations.empty:

        print("\n----- RECOMMENDED NETFLIX TITLES -----")

        print(
            recommendations.to_string(index=False)
        )

        # Evaluate recommendations
        evaluate_recommendations(recommendations)

        # Save recommendations
        save_recommendations(recommendations)

    print("\n================================")
    print("TASK 3 EXECUTION FINISHED!")
    print("================================")


# ==========================================
# 11. EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
