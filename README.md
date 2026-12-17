# 🎬 Netflix Business Insights Dashboard

An end-to-end Data Science and Machine Learning project that analyzes Netflix Movies and TV Shows data to discover content trends, build recommendation and prediction models, and generate actionable business insights through an interactive Streamlit dashboard.

## 📌 Project Overview

The Netflix Business Insights Dashboard helps explore Netflix's content catalog using data analysis, machine learning, and interactive visualizations.

The project covers the complete Data Science workflow, including:

- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Content-Based Recommendation System
- Future Content Trend Prediction
- Machine Learning Classification
- Interactive Business Insights Dashboard

## 🎯 Project Objectives

- Analyze Netflix content distribution and trends.
- Identify popular countries and genres.
- Explore Movies and TV Shows based on different attributes.
- Build a content-based recommendation system.
- Predict future content release trends.
- Develop a classification model to identify Movies and TV Shows.
- Present analytical findings through an interactive dashboard.
- Generate data-driven business recommendations.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Model Saving | Joblib |
| Dashboard | Streamlit |
| Development Tools | VS Code, Jupyter Notebook, Git, GitHub |

## 📂 Project Structure

```text
Netflix_Business_Insights_Dashboard/
│
├── data/
│   ├── netflix_titles.csv
│   └── netflix_cleaned.csv
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── analysis.py
│   ├── visualization.py
│   ├── recommendation.py
│   ├── prediction.py
│   ├── classification.py
│   └── business_insights.py
│
├── outputs/
│   ├── charts/
│   ├── task5_classification/
│   └── task6_business_dashboard/
│
├── models/
│   ├── recommendation_model.pkl
│   ├── trend_model.pkl
│   └── task5_classification/
│       └── classification_model.pkl
│
├── dashboard.py
├── app.py
├── style.css
├── requirements.txt
└── README.md
```

## 📊 Project Tasks

### Task 1: Data Cleaning and Preprocessing

- Loaded the original Netflix dataset.
- Handled missing values.
- Cleaned and transformed dataset columns.
- Extracted useful date and duration information.
- Generated a cleaned dataset for further analysis.

**Output:** `data/netflix_cleaned.csv`

### Task 2: Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand:

- Movie and TV Show distribution.
- Top content-producing countries.
- Popular content categories.
- Year-wise content release trends.
- Content distribution using visualizations.

**Output:** EDA reports, summary CSV files, and charts.

### Task 3: Content-Based Recommendation System

Developed a content-based recommendation system using:

- TF-IDF Vectorization
- Text Feature Engineering
- Cosine Similarity

Content attributes such as director, country, genre, rating, and duration are used to identify similar titles.

**Output:** Recommendation model and recommendation results.

### Task 4: Future Content Trend Prediction

Developed machine learning models to analyze historical yearly content release trends.

Models used:

- Linear Regression
- Random Forest Regressor

Model evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The selected model generates exploratory predictions for future years.

**Output:** Trend prediction model, evaluation results, forecast CSV, and prediction chart.

### Task 5: Machine Learning Classification

Developed a classification model to predict whether a Netflix title is a Movie or a TV Show.

Models used:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

The best-performing model is selected using weighted F1 Score.

**Output:** Trained classification model, model comparison, classification report, and confusion matrix.

### Task 6: Business Insights Dashboard

Developed an interactive Streamlit dashboard to present analytical findings.

**Dashboard features:**

- Dataset upload and preview.
- Dataset information.
- Interactive content type filters.
- Release year filters.
- Country filters.
- Total titles, Movies, and TV Shows KPIs.
- Content type distribution.
- Yearly release trends.
- Top 10 countries.
- Top 10 genres.
- Content rating distribution.
- Future trend prediction results.
- Business insights and recommendations.
- Downloadable business insights report.

## 📈 Business Insights

The project generates insights from the available Netflix dataset, including:

- Content distribution between Movies and TV Shows.
- Countries contributing the most titles.
- Popular genres and categories.
- Content release patterns over the years.
- Distribution of content ratings.

### Business Recommendations

1. Analyze popular genres to identify content categories for further research.
2. Study country-level content distribution to understand regional content patterns.
3. Compare Movies and TV Shows to evaluate the platform's content mix.
4. Use historical trends to support exploratory content planning.

*Note: The dataset does not contain actual revenue, customer engagement, subscription, or viewing-hour information. Therefore, recommendations are based on catalog analysis rather than verified business performance.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Netflix_Business_Insights_Dashboard
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## ▶️ How to Run the Project

Run the following commands from the project root directory.

### Data Cleaning

```bash
python -m src.data_cleaning
```

### Exploratory Data Analysis

```bash
python -m src.analysis
```

### Recommendation System

```bash
python -m src.recommendation
```

### Trend Prediction

```bash
python -m src.prediction
```

### Classification Model

```bash
python -m src.classification
```

### Business Insights

```bash
python -m src.business_insights
```

### Launch Interactive Dashboard

```bash
python -m streamlit run dashboard.py
```

The dashboard will open in your web browser.

## 📁 Dataset

The project uses the Netflix Movies and TV Shows dataset.

Main dataset fields include:

- show_id
- type
- title
- director
- country
- date_added
- release_year
- rating
- duration
- listed_in

Additional derived features are created during preprocessing.

## 🔍 Model Evaluation

Machine learning models are evaluated using appropriate performance metrics.

For classification, Accuracy, Precision, Recall, F1 Score, and Confusion Matrix are used.

For trend prediction, MAE, RMSE, and R² Score are used.

The recommendation system uses TF-IDF features and cosine similarity to identify similar titles.

## 🚀 Future Enhancements

- Integrate additional Netflix datasets.
- Improve recommendation quality using advanced recommendation techniques.
- Experiment with additional time-series forecasting models.
- Add unseen-data prediction functionality.
- Deploy the dashboard using Streamlit Community Cloud.
- Integrate additional business performance data when available.

## 👨‍💻 Project Information

**Project Name:** Netflix Business Insights Dashboard

**Domain:** Data Science and Machine Learning

**Programming Language:** Python

**Dashboard Framework:** Streamlit

**Project Type:** End-to-End Data Science Project

**Purpose:** Data Science Internship Project

---

## 📜 Disclaimer

This project is developed for educational and analytical purposes. It uses publicly available Netflix catalog data and does not represent official Netflix business data or internal company metrics.