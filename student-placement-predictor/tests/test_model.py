"""Unit tests for the Student Placement Analytics & Predictor ML pipeline."""

import pandas as pd

from model import (
    REQUIRED_COLUMNS,
    generate_sample_dataset,
    predict_student,
    train_models,
    validate_dataset,
)


def test_generate_sample_dataset_schema() -> None:
    df = generate_sample_dataset(num_students=120, seed=7)
    assert len(df) == 120
    for col in REQUIRED_COLUMNS:
        assert col in df.columns
    is_valid, msg = validate_dataset(df)
    assert is_valid, msg


def test_validate_dataset_rejects_missing_columns() -> None:
    df = pd.DataFrame({"cgpa": [8.1, 7.5]})
    is_valid, msg = validate_dataset(df)
    assert not is_valid
    assert "Missing required columns" in msg


def test_train_models_and_predict() -> None:
    df = generate_sample_dataset(num_students=300, seed=42)
    models = train_models(df)

    assert models.metrics["accuracy"] >= 0.70
    assert 0.0 <= models.metrics["f1"] <= 1.0
    assert len(models.feature_importance) > 0

    strong_student = {
        "department": "Computer Science",
        "cgpa": 9.1,
        "internships": 2,
        "projects": 4,
        "certifications": 3,
        "coding_score": 88.0,
        "communication_score": 85.0,
        "backlogs": 0,
    }
    strong_pred = predict_student(models, strong_student)
    assert strong_pred["placed"] is True
    assert strong_pred["placement_probability"] > 0.5
    assert strong_pred["estimated_package_lpa"] > 3.0

    weak_student = {
        "department": "Mechanical",
        "cgpa": 5.2,
        "internships": 0,
        "projects": 1,
        "certifications": 0,
        "coding_score": 30.0,
        "communication_score": 35.0,
        "backlogs": 3,
    }
    weak_pred = predict_student(models, weak_student)
    assert weak_pred["placed"] is False
    assert weak_pred["estimated_package_lpa"] == 0.0
    assert len(weak_pred["recommendations"]) >= 1
