# 🎓 Student Placement Analytics & Predictor

A clean, end-to-end Machine Learning & Data Visualization web application built with **Streamlit**, **Scikit-Learn**, **Pandas**, and **Altair**.

## Features
- **Interactive Overview & EDA**: KPI cards, department-wise placement breakdown, CGPA vs. salary package scatter plot, and skill comparisons with sidebar filters.
- **ML Placement & Package Predictor**: Uses a `RandomForestClassifier` to predict placement likelihood and a `RandomForestRegressor` to estimate starting CTC (in LPA), paired with personalized improvement tips.
- **Model Insights**: Displays Accuracy, Precision, Recall, F1 Score, Package $R^2$, feature importance chart, and confusion matrix.
- **Data Explorer & Custom CSV Upload**: Upload your own student CSV dataset, search records, view summary statistics, and export filtered CSV reports.

## Project Structure
```text
student-placement-predictor/
├── app.py                  # Main Streamlit dashboard & UI
├── model.py                # Dataset generator, ML pipelines, evaluation & prediction
├── data/
│   └── students_data.csv   # Sample 350-student placement dataset
├── tests/
│   └── test_model.py       # Unit tests for ML pipeline and predictions
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## How to Run
1. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Run unit tests:
   ```bash
   python -m pytest
   ```
4 run 
python -m streamlit run app.py
