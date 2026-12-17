
"""
Project: Netflix Business Insights Dashboard
Task 5: Machine Learning Classification Model

Objective:
Predict whether a Netflix title is a Movie or a TV Show.
"""

# ==================================================
# 1. IMPORT LIBRARIES
# ==================================================

from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# 2. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "task5_classification"

MODEL_DIR = BASE_DIR / "models" / "task5_classification"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "classification_model.pkl"


# ==================================================
# 3. LOAD DATASET
# ==================================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)

    if "type" not in df.columns:
        raise ValueError("Target column 'type' not found.")

    return df


# ==================================================
# 4. FEATURE SELECTION
# ==================================================

def prepare_features(df):

    # Numerical features
    # duration_value is excluded to avoid direct target leakage.

    numerical_features = [
        "release_year",
        "added_year"
    ]

    # Categorical features

    categorical_features = [
        "rating",
        "country",
        "listed_in"
    ]

    selected_features = (
        numerical_features + categorical_features
    )

    # Check missing columns

    missing_columns = [
        col for col in selected_features
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    # Prepare X and y

    X = df[selected_features].copy()

    y = df["type"].copy()

    # Remove rows with missing target

    valid_rows = y.notna()

    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    y = y.astype(str).str.strip()

    # Keep only valid target classes

    valid_classes = ["Movie", "TV Show"]

    valid_target = y.isin(valid_classes)

    X = X.loc[valid_target]
    y = y.loc[valid_target]

    print("\nSelected Features:")
    print(selected_features)

    print("\nTarget Classes:")
    print(y.value_counts())

    return X, y, numerical_features, categorical_features


# ==================================================
# 5. BUILD PREPROCESSING PIPELINE
# ==================================================

def build_preprocessor(
    numerical_features,
    categorical_features
):

    # Numerical preprocessing

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical preprocessing

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine both pipelines

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_pipeline,
                numerical_features
            ),
            (
                "cat",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    return preprocessor


# ==================================================
# 6. TRAIN TEST SPLIT
# ==================================================

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


# ==================================================
# 7. CLASSIFICATION MODELS
# ==================================================

def build_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
    }

    return models


# ==================================================
# 8. TRAIN AND EVALUATE MODELS
# ==================================================

def train_and_evaluate(
    models,
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test
):

    results = []

    trained_models = {}

    for model_name, classifier in models.items():

        print(f"\nTraining {model_name}...")

        # Create complete ML pipeline

        model_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )

        # Train

        model_pipeline.fit(X_train, y_train)

        # Predict

        y_pred = model_pipeline.predict(X_test)

        # Calculate metrics

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        trained_models[model_name] = model_pipeline

        print(
            f"{model_name} Accuracy: {accuracy:.4f}"
        )

    # Create comparison DataFrame

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    # Save comparison

    results_path = (
        OUTPUT_DIR / "classification_model_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\nModel Comparison:")
    print(results_df.to_string(index=False))

    print("\nComparison saved:", results_path)

    return results_df, trained_models


# ==================================================
# 9. SELECT BEST MODEL
# ==================================================

def select_best_model(results_df, trained_models):

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    best_f1 = results_df.iloc[0]["F1 Score"]

    print("\nBest Classification Model:", best_model_name)

    print(
        "Best Model F1 Score:",
        round(best_f1, 4)
    )

    return best_model_name, best_model


# ==================================================
# 10. SAVE BEST MODEL
# ==================================================

def save_best_model(
    best_model,
    best_model_name,
    features
):

    model_bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "features": features
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH
    )

    print("\nBest classification model saved successfully!")

    print("Saved path:", MODEL_PATH)


# ==================================================
# 11. GENERATE CLASSIFICATION REPORT
# ==================================================

def generate_classification_report(
    best_model,
    X_test,
    y_test,
    best_model_name
):

    y_pred = best_model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    report_path = (
        OUTPUT_DIR / "classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "NETFLIX CLASSIFICATION MODEL REPORT\n"
        )

        file.write("=" * 45 + "\n\n")

        file.write(
            f"Selected Model: {best_model_name}\n\n"
        )

        file.write(report)

    print("\nClassification Report:")
    print(report)

    print("Report saved:", report_path)


# ==================================================
# 12. CONFUSION MATRIX
# ==================================================

def create_confusion_matrix(
    best_model,
    X_test,
    y_test
):

    y_pred = best_model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=best_model.classes_
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=best_model.classes_,
        yticklabels=best_model.classes_
    )

    plt.title(
        "Netflix Content Classification - Confusion Matrix"
    )

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.tight_layout()

    chart_path = (
        OUTPUT_DIR / "classification_confusion_matrix.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nConfusion matrix saved:", chart_path)


# ==================================================
# 13. MAIN FUNCTION
# ==================================================

def main():

    print("\n======================================")
    print("TASK 5: ML CLASSIFICATION MODEL")
    print("======================================")

    # Step 1: Load dataset

    df = load_data()

    # Step 2: Feature selection

    (
        X,
        y,
        numerical_features,
        categorical_features
    ) = prepare_features(df)

    # Step 3: Build preprocessor

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features
    )

    # Step 4: Split dataset

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_data(X, y)

    # Step 5: Build models

    models = build_models()

    # Step 6: Train and compare

    results_df, trained_models = train_and_evaluate(
        models,
        preprocessor,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Step 7: Select best model

    best_model_name, best_model = select_best_model(
        results_df,
        trained_models
    )

    # Step 8: Save model with feature names

    save_best_model(
        best_model,
        best_model_name,
        X.columns.tolist()
    )

    # Step 9: Classification report

    generate_classification_report(
        best_model,
        X_test,
        y_test,
        best_model_name
    )

    # Step 10: Confusion matrix

    create_confusion_matrix(
        best_model,
        X_test,
        y_test
    )

    print("\n======================================")
    print("TASK 5 EXECUTION COMPLETED SUCCESSFULLY!")
    print("======================================")


# ==================================================
# 14. RUN PROJECT
# ==================================================

if __name__ == "__main__":
    main()
