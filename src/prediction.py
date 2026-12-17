
# ============================================================
# PROJECT: NETFLIX BUSINESS INSIGHTS DASHBOARD
# TASK 4: TREND PREDICTION ANALYSIS
#
# DESCRIPTION:
# Analyze historical Netflix content trends and forecast
# future content growth using machine learning algorithms.
#
# TASK WORKFLOW:
# 1. Prepare release-year data.
# 2. Analyze yearly content trends.
# 3. Build forecasting models.
# 4. Visualize future predictions.
# 5. Interpret results.
#
# SKILLS COVERED:
# - Time Series Analysis
# - Forecasting Techniques
# - Model Evaluation
# - Predictive Analytics
#
# KEY FEATURES:
# - Trend Analysis
# - Forecasting
# - Predictive Modeling
# - Data Visualization
# ============================================================


# ========================= IMPORT LIBRARIES =========================

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ========================= 1. PROJECT PATHS =========================

# Get the main project directory.
# This Python file is inside the src folder.
BASE_DIR = Path(__file__).resolve().parent.parent

# Path of the cleaned Netflix dataset.
DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"

# Folder for storing analysis results.
OUTPUT_DIR = BASE_DIR / "outputs"

# Folder for saving trained machine learning models.
MODEL_DIR = BASE_DIR / "models"

# Folder for storing visualization charts.
CHART_DIR = OUTPUT_DIR / "charts"

# Automatically create folders if they do not exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Path where the final forecasting model will be saved.
MODEL_PATH = MODEL_DIR / "trend_model.pkl"


# ========================= 2. LOAD DATASET =========================

def load_data():
    """
    Load the cleaned Netflix dataset.

    Returns:
        DataFrame containing Netflix movie and TV show records.
    """

    # Check whether the dataset file exists.
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # Load CSV data using Pandas.
    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Check whether the required column exists.
    if "release_year" not in df.columns:
        raise ValueError(
            "Required column 'release_year' is missing."
        )

    return df


# ========================= 3. PREPARE RELEASE-YEAR DATA =========================

def prepare_yearly_data(df):
    """
    Prepare yearly content data for trend analysis.

    Group Netflix titles according to release year
    and calculate the number of titles released each year.
    """

    # Convert release_year into numeric format.
    # Invalid values are converted into NaN.
    df["release_year"] = pd.to_numeric(
        df["release_year"],
        errors="coerce"
    )

    # Remove records where release year is missing.
    df = df.dropna(subset=["release_year"]).copy()

    # Convert release year into integer format.
    df["release_year"] = df["release_year"].astype(int)

    # Remove invalid historical years.
    df = df[df["release_year"] > 1900].copy()

    # Group data by release year and count titles.
    yearly_data = (
        df.groupby("release_year")
        .size()
        .reset_index(name="content_count")
        .sort_values("release_year")
        .reset_index(drop=True)
    )

    # Save yearly content statistics.
    yearly_data.to_csv(
        OUTPUT_DIR / "yearly_trend_data.csv",
        index=False
    )

    print("\nYearly data prepared successfully!")
    print(yearly_data.head())

    print("\nTotal yearly observations:", len(yearly_data))

    return yearly_data


# ========================= 4. ANALYZE YEARLY CONTENT TRENDS =========================

def analyze_yearly_trends(yearly_data):
    """
    Analyze historical Netflix content trends.

    Identify:
    - Highest content release year.
    - Lowest content release year.
    - Average yearly content count.
    """

    print("\n========== YEARLY TREND ANALYSIS ==========")

    # Find the year with the highest number of titles.
    highest_year = yearly_data.loc[
        yearly_data["content_count"].idxmax()
    ]

    # Find the year with the lowest number of titles.
    lowest_year = yearly_data.loc[
        yearly_data["content_count"].idxmin()
    ]

    # Calculate average yearly content.
    average_content = yearly_data[
        "content_count"
    ].mean()

    print(
        "\nHighest content year:",
        int(highest_year["release_year"])
    )

    print(
        "Highest content count:",
        int(highest_year["content_count"])
    )

    print(
        "\nLowest content year:",
        int(lowest_year["release_year"])
    )

    print(
        "Lowest content count:",
        int(lowest_year["content_count"])
    )

    print(
        "\nAverage yearly content:",
        round(average_content, 2)
    )


# ========================= 5. CHRONOLOGICAL TRAIN-TEST SPLIT =========================

def split_data(yearly_data):
    """
    Split yearly data into training and testing datasets.

    The first 80% of years are used for training.
    The latest 20% of years are used for testing.

    Chronological splitting prevents future observations
    from being used to train a model that predicts the past.
    """

    # Input feature: release year.
    X = yearly_data[["release_year"]]

    # Target variable: number of titles.
    y = yearly_data["content_count"]

    # Calculate the 80% training split position.
    split_index = int(len(yearly_data) * 0.80)

    # Check whether sufficient observations are available.
    if split_index < 2 or split_index >= len(yearly_data):
        raise ValueError(
            "Not enough yearly observations for train-test split."
        )

    # Select earlier years for model training.
    X_train = X.iloc[:split_index]
    y_train = y.iloc[:split_index]

    # Select later years for model testing.
    X_test = X.iloc[split_index:]
    y_test = y.iloc[split_index:]

    print("\n========== TRAIN-TEST SPLIT ==========")

    print(
        "Training years:",
        X_train["release_year"].min(),
        "to",
        X_train["release_year"].max()
    )

    print(
        "Testing years:",
        X_test["release_year"].min(),
        "to",
        X_test["release_year"].max()
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


# ========================= 6. BUILD FORECASTING MODELS =========================

def build_models():
    """
    Initialize regression algorithms for content trend prediction.

    Linear Regression:
        Identifies a linear relationship between release year
        and yearly content count.

    Random Forest Regression:
        Uses multiple decision trees to learn nonlinear patterns.
    """

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            random_state=42
        )

    }

    return models


# ========================= 7. TRAIN AND EVALUATE MODELS =========================

def evaluate_models(
    models,
    X_train,
    X_test,
    y_train,
    y_test
):
    """
    Train and evaluate each forecasting model.

    Evaluation metrics:

    MAE:
        Measures average absolute prediction error.

    RMSE:
        Measures prediction error while penalizing
        larger errors more strongly.

    R2:
        Measures how much variation in the test data
        is explained by the model.
    """

    results = []

    trained_models = {}

    # Train and evaluate each model.
    for model_name, model in models.items():

        # Train the model using historical training data.
        model.fit(X_train, y_train)

        # Predict content counts for testing years.
        predictions = model.predict(X_test)

        # Calculate Mean Absolute Error.
        mae = mean_absolute_error(
            y_test,
            predictions
        )

        # Calculate Root Mean Squared Error.
        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        # Calculate R-squared score.
        r2 = r2_score(
            y_test,
            predictions
        )

        # Store model performance results.
        results.append({

            "Model": model_name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2_Score": round(r2, 4)

        })

        # Store the trained model.
        trained_models[model_name] = model

        print(f"\n{model_name} Results")

        print("MAE:", round(mae, 2))
        print("RMSE:", round(rmse, 2))
        print("R2 Score:", round(r2, 4))

    # Convert model results into a DataFrame.
    results_df = pd.DataFrame(results)

    # Save model comparison results.
    results_df.to_csv(
        OUTPUT_DIR / "model_evaluation.csv",
        index=False
    )

    return results_df, trained_models


# ========================= 8. SELECT BEST MODEL =========================

def select_best_model(results_df, trained_models):
    """
    Select the model with the lowest RMSE.

    Lower RMSE indicates smaller prediction errors
    on the test dataset.
    """

    # Find the row containing the minimum RMSE.
    best_model_name = results_df.loc[
        results_df["RMSE"].idxmin(),
        "Model"
    ]

    print("\n========== BEST MODEL ==========")
    print("Selected model:", best_model_name)

    return best_model_name, trained_models[best_model_name]


# ========================= 9. TRAIN FINAL MODEL =========================

def train_final_model(best_model_name, yearly_data):
    """
    Retrain the selected algorithm using all historical data.

    Save the final trained model in the models folder.
    """

    # Select the complete historical input and target data.
    X = yearly_data[["release_year"]]
    y = yearly_data["content_count"]

    # Initialize the selected algorithm.
    if best_model_name == "Linear Regression":

        final_model = LinearRegression()

    else:

        final_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            random_state=42
        )

    # Train the model on all available historical observations.
    final_model.fit(X, y)

    # Store model information and metadata.
    model_data = {

        "model": final_model,
        "model_name": best_model_name,
        "feature_name": "release_year",
        "target_name": "content_count"

    }

    # Save model using Joblib.
    joblib.dump(model_data, MODEL_PATH)

    print("\nFinal model trained successfully!")
    print("Model saved at:", MODEL_PATH)

    return final_model


# ========================= 10. FORECAST FUTURE CONTENT GROWTH =========================

def forecast_future(final_model, yearly_data):
    """
    Forecast Netflix content counts for the next five years.

    The forecast begins after the latest year available
    in the historical dataset.
    """

    # Find the latest historical release year.
    last_year = int(
        yearly_data["release_year"].max()
    )

    # Generate the next five years.
    future_years = np.arange(
        last_year + 1,
        last_year + 6
    )

    # Convert future years into a DataFrame.
    future_df = pd.DataFrame({
        "release_year": future_years
    })

    # Generate predictions using the trained model.
    predictions = final_model.predict(future_df)

    # Round predictions and prevent negative content counts.
    future_df["predicted_content_count"] = (
        np.maximum(
            np.round(predictions),
            0
        ).astype(int)
    )

    # Save future forecast results.
    future_df.to_csv(
        OUTPUT_DIR / "future_trend_predictions.csv",
        index=False
    )

    print("\n========== FUTURE CONTENT FORECAST ==========")

    print(future_df.to_string(index=False))

    return future_df


# ========================= 11. VISUALIZE FUTURE PREDICTIONS =========================

def visualize_predictions(yearly_data, future_df):
    """
    Visualize historical content counts and future predictions.

    A line chart is created to compare historical
    and predicted Netflix content trends.
    """

    plt.figure(figsize=(12, 6))

    # Plot historical content counts.
    plt.plot(
        yearly_data["release_year"],
        yearly_data["content_count"],
        label="Historical Content",
        marker="o"
    )

    # Plot future predicted content counts.
    plt.plot(
        future_df["release_year"],
        future_df["predicted_content_count"],
        label="Predicted Content",
        marker="o",
        linestyle="--"
    )

    # Mark the beginning of the forecast period.
    plt.axvline(
        yearly_data["release_year"].max(),
        linestyle=":",
        label="Forecast Start"
    )

    # Add chart title and axis labels.
    plt.title(
        "Netflix Historical and Future Content Trends"
    )

    plt.xlabel("Release Year")
    plt.ylabel("Number of Titles")

    # Display legend and grid.
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save chart inside outputs/charts.
    chart_path = (
        CHART_DIR / "future_trend_prediction.png"
    )

    plt.savefig(
        chart_path,
        dpi=300
    )

    # Close chart to release memory.
    plt.close()

    print("\nTrend chart saved at:", chart_path)


# ========================= 12. INTERPRET PREDICTION RESULTS =========================

def interpret_results(
    yearly_data,
    future_df,
    best_model_name
):
    """
    Interpret the forecast results.

    Compare the first future prediction with the historical
    yearly average and generate a written report.
    """

    # Calculate average historical content count.
    historical_average = yearly_data[
        "content_count"
    ].mean()

    # Get the first future prediction.
    first_prediction = future_df.iloc[0][
        "predicted_content_count"
    ]

    # Get the last future prediction.
    last_prediction = future_df.iloc[-1][
        "predicted_content_count"
    ]

    # Compare future estimate with historical average.
    if first_prediction > historical_average:

        trend = "Above the historical yearly average"

    elif first_prediction < historical_average:

        trend = "Below the historical yearly average"

    else:

        trend = "Approximately equal to the historical yearly average"

    # Prepare a text report.
    report = f"""
NETFLIX TREND PREDICTION REPORT
======================================

Selected Model:
{best_model_name}

Historical Years:
{yearly_data['release_year'].min()} to
{yearly_data['release_year'].max()}

Average Historical Yearly Content:
{historical_average:.2f}

First Forecast Year:
{int(future_df.iloc[0]['release_year'])}

First Predicted Content Count:
{int(first_prediction)}

Last Forecast Year:
{int(future_df.iloc[-1]['release_year'])}

Last Predicted Content Count:
{int(last_prediction)}

Trend Interpretation:
The first predicted yearly content count is
{trend}.

These predictions are estimates based on historical
release-year patterns. They are not confirmed future
Netflix releases.
"""

    # Save the interpretation report.
    report_path = (
        OUTPUT_DIR / "trend_prediction_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\n========== TREND INTERPRETATION ==========")
    print(report)


# ========================= 13. MAIN FUNCTION =========================

def main():
    """
    Execute the complete Task 4 workflow.

    This function connects all analysis, training,
    forecasting, evaluation and visualization steps.
    """

    # Step 1: Load cleaned Netflix dataset.
    df = load_data()

    # Step 2: Prepare yearly release data.
    yearly_data = prepare_yearly_data(df)

    # Step 3: Analyze historical content trends.
    analyze_yearly_trends(yearly_data)

    # Step 4: Perform chronological train-test split.
    X_train, X_test, y_train, y_test = split_data(
        yearly_data
    )

    # Step 5: Build forecasting models.
    models = build_models()

    # Step 6: Train and evaluate forecasting models.
    results_df, trained_models = evaluate_models(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Step 7: Select the best model based on RMSE.
    best_model_name, best_model = select_best_model(
        results_df,
        trained_models
    )

    # Step 8: Retrain the selected model on all historical data.
    final_model = train_final_model(
        best_model_name,
        yearly_data
    )

    # Step 9: Forecast the next five years.
    future_df = forecast_future(
        final_model,
        yearly_data
    )

    # Step 10: Visualize historical and future trends.
    visualize_predictions(
        yearly_data,
        future_df
    )

    # Step 11: Generate a written interpretation report.
    interpret_results(
        yearly_data,
        future_df,
        best_model_name
    )

    print("\n========================================")
    print("TASK 4 EXECUTION COMPLETED SUCCESSFULLY!")
    print("========================================")


# ========================= 14. PROGRAM ENTRY POINT =========================

# Run the main function when this module is executed directly.
# Terminal command:
# python -m src.prediction

if __name__ == "__main__":
    main()
