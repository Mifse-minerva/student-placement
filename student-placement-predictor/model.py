"""Data loading, ML model training, evaluation, and prediction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "students_data.csv"

FEATURE_COLUMNS = [
    "department",
    "cgpa",
    "internships",
    "projects",
    "certifications",
    "coding_score",
    "communication_score",
    "backlogs",
]

REQUIRED_COLUMNS = FEATURE_COLUMNS + ["placed", "package_lpa"]

DEPARTMENTS = ["Computer Science", "Information Tech", "Electronics", "Mechanical", "Civil"]


@dataclass
class TrainedModels:
    """Container for trained placement classifier, package regressor, and metrics."""

    classifier: Pipeline
    regressor: Pipeline
    metrics: dict[str, Any]
    feature_importance: pd.DataFrame
    confusion_matrix_df: pd.DataFrame


def generate_sample_dataset(num_students: int = 350, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic student placement dataset."""
    rng = np.random.default_rng(seed)

    departments = rng.choice(DEPARTMENTS, size=num_students, p=[0.35, 0.25, 0.20, 0.12, 0.08])
    cgpa = np.round(np.clip(rng.normal(7.6, 1.05, size=num_students), 5.0, 9.9), 2)
    internships = rng.choice([0, 1, 2, 3], size=num_students, p=[0.22, 0.42, 0.26, 0.10])
    projects = rng.integers(1, 6, size=num_students)
    certifications = rng.integers(0, 5, size=num_students)
    coding_score = np.round(np.clip(rng.normal(68, 15, size=num_students), 25, 100), 1)
    communication_score = np.round(np.clip(rng.normal(72, 13, size=num_students), 30, 100), 1)
    backlogs = rng.choice([0, 1, 2, 3], size=num_students, p=[0.68, 0.18, 0.10, 0.04])

    dept_bonus = np.where(
        np.isin(departments, ["Computer Science", "Information Tech"]),
        0.55,
        np.where(departments == "Electronics", 0.2, -0.2),
    )

    # Compute placement score via a realistic weighted combination + small noise
    readiness_score = (
        (cgpa - 7.0) * 1.15
        + internships * 0.75
        + projects * 0.35
        + certifications * 0.22
        + (coding_score - 65) * 0.045
        + (communication_score - 65) * 0.03
        - backlogs * 1.1
        + dept_bonus
        + rng.normal(0, 0.65, size=num_students)
    )
    placed = (readiness_score > 1.45).astype(int)

    # Package in LPA (Lakhs Per Annum) for placed students, 0.0 if not placed
    raw_package = (
        3.2
        + np.maximum(cgpa - 6.0, 0) * 1.1
        + internships * 1.15
        + projects * 0.45
        + (coding_score - 50) * 0.075
        + (communication_score - 50) * 0.03
        + np.where(np.isin(departments, ["Computer Science", "Information Tech"]), 1.4, 0.0)
        + rng.normal(0, 0.85, size=num_students)
    )
    package_lpa = np.where(placed == 1, np.round(np.clip(raw_package, 3.0, 24.0), 2), 0.0)

    df = pd.DataFrame(
        {
            "student_id": [f"STU{1001 + i}" for i in range(num_students)],
            "department": departments,
            "cgpa": cgpa,
            "internships": internships,
            "projects": projects,
            "certifications": certifications,
            "coding_score": coding_score,
            "communication_score": communication_score,
            "backlogs": backlogs,
            "placed": placed,
            "package_lpa": package_lpa,
        }
    )
    return df


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the student dataset from CSV, generating it if missing."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_sample_dataset()
        df.to_csv(csv_path, index=False)
        return df
    return pd.read_csv(csv_path)


def validate_dataset(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate that an uploaded or loaded DataFrame has all required columns."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        return False, f"Missing required columns: {', '.join(missing)}"
    if len(df) < 30:
        return False, "Dataset must contain at least 30 rows to train the ML models."
    placed_counts = df["placed"].value_counts()
    if len(placed_counts) < 2 or placed_counts.min() < 5:
        return False, "Dataset must include at least 5 placed and 5 not-placed student records."
    return True, "Dataset is valid."


def _build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline for categorical and numerical features."""
    categorical_features = ["department"]
    numeric_features = [col for col in FEATURE_COLUMNS if col != "department"]

    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )


def train_models(df: pd.DataFrame, random_state: int = 42) -> TrainedModels:
    """Train placement classifier and package regressor, returning models and metrics."""
    X = df[FEATURE_COLUMNS]
    y_placed = df["placed"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_placed, test_size=0.2, random_state=random_state, stratify=y_placed
    )

    classifier = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=150, random_state=random_state)),
        ]
    )
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Not Placed", "Actual: Placed"],
        columns=["Pred: Not Placed", "Pred: Placed"],
    )

    # Extract readable feature importances
    ohe = classifier.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(["department"]))
    num_names = [col for col in FEATURE_COLUMNS if col != "department"]
    all_feature_names = cat_names + num_names
    importances = classifier.named_steps["model"].feature_importances_

    feature_importance = (
        pd.DataFrame({"feature": all_feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Train package regressor on placed students only
    placed_df = df[df["placed"] == 1]
    X_pkg = placed_df[FEATURE_COLUMNS]
    y_pkg = placed_df["package_lpa"].astype(float)

    Xp_train, Xp_test, yp_train, yp_test = train_test_split(
        X_pkg, y_pkg, test_size=0.2, random_state=random_state
    )

    regressor = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=150, random_state=random_state)),
        ]
    )
    regressor.fit(Xp_train, yp_train)
    yp_pred = regressor.predict(Xp_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "package_r2": float(r2_score(yp_test, yp_pred)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }

    return TrainedModels(
        classifier=classifier,
        regressor=regressor,
        metrics=metrics,
        feature_importance=feature_importance,
        confusion_matrix_df=cm_df,
    )


def predict_student(models: TrainedModels, student_input: dict[str, Any]) -> dict[str, Any]:
    """Predict placement status, probability, estimated package, and recommendations."""
    input_df = pd.DataFrame([student_input])[FEATURE_COLUMNS]
    placed_prob = float(models.classifier.predict_proba(input_df)[0][1])
    is_placed = placed_prob >= 0.5
    estimated_package = float(models.regressor.predict(input_df)[0]) if is_placed else 0.0

    tips: list[str] = []
    if student_input["cgpa"] < 7.0:
        tips.append("Aim to raise CGPA above 7.0 to clear most company eligibility cutoffs.")
    if student_input["internships"] == 0:
        tips.append("Complete at least 1 internship to gain practical industry exposure.")
    if student_input["projects"] < 3:
        tips.append("Build 2–3 solid portfolio projects demonstrating end-to-end skills.")
    if student_input["coding_score"] < 65:
        tips.append("Practice DSA and problem-solving to push coding score above 70.")
    if student_input["communication_score"] < 65:
        tips.append("Practice mock interviews and group discussions to boost communication.")
    if student_input["backlogs"] > 0:
        tips.append("Clear active backlogs as early as possible before placement drives.")
    if not tips:
        tips.append("Strong overall profile! Focus on company-specific mock interviews.")

    return {
        "placed": is_placed,
        "placement_probability": placed_prob,
        "estimated_package_lpa": round(estimated_package, 2),
        "recommendations": tips,
    }
