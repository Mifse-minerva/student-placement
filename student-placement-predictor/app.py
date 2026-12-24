"""Streamlit application for Student Placement Analytics & Prediction."""

from __future__ import annotations

import io

import altair as alt
import pandas as pd
import streamlit as st

from model import (
    DEPARTMENTS,
    TrainedModels,
    load_dataset,
    predict_student,
    train_models,
    validate_dataset,
)

st.set_page_config(
    page_title="Student Placement Analytics & Predictor",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner="Training placement prediction models...")
def get_trained_models(data_json: str) -> TrainedModels:
    """Cache trained ML models keyed by serialized dataset content."""
    df = pd.read_json(io.StringIO(data_json), orient="split")
    return train_models(df)


def render_sidebar(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Render sidebar data uploader and global analytics filters."""
    st.sidebar.header("Data & Filters")

    uploaded_file = st.sidebar.file_uploader(
        "Upload custom student CSV (optional)",
        type=["csv"],
        help="CSV must include department, cgpa, internships, projects, certifications, "
        "coding_score, communication_score, backlogs, placed, and package_lpa.",
    )

    active_df = df
    if uploaded_file is not None:
        try:
            custom_df = pd.read_csv(uploaded_file)
            is_valid, message = validate_dataset(custom_df)
            if is_valid:
                active_df = custom_df
                st.sidebar.success("Custom dataset loaded.")
            else:
                st.sidebar.error(message)
        except Exception as exc:
            st.sidebar.error(f"Could not read CSV: {exc}")

    st.sidebar.divider()
    st.sidebar.subheader("Dashboard Filters")

    available_depts = sorted(active_df["department"].dropna().unique().tolist())
    selected_depts = st.sidebar.multiselect(
        "Department",
        options=available_depts,
        default=available_depts,
    )

    cgpa_min = float(active_df["cgpa"].min())
    cgpa_max = float(active_df["cgpa"].max())
    cgpa_range = st.sidebar.slider(
        "CGPA Range",
        min_value=cgpa_min,
        max_value=cgpa_max,
        value=(cgpa_min, cgpa_max),
        step=0.1,
    )

    status_filter = st.sidebar.radio(
        "Placement Status",
        options=["All", "Placed", "Not Placed"],
        horizontal=True,
    )

    filtered = active_df[
        active_df["department"].isin(selected_depts)
        & active_df["cgpa"].between(cgpa_range[0], cgpa_range[1])
    ]
    if status_filter == "Placed":
        filtered = filtered[filtered["placed"] == 1]
    elif status_filter == "Not Placed":
        filtered = filtered[filtered["placed"] == 0]

    return active_df, filtered


def render_overview_tab(filtered_df: pd.DataFrame) -> None:
    """Render KPI metrics and exploratory charts."""
    if filtered_df.empty:
        st.warning("No student records match the selected filters.")
        return

    total_students = len(filtered_df)
    placed_df = filtered_df[filtered_df["placed"] == 1]
    placement_rate = (len(placed_df) / total_students) * 100
    avg_cgpa = filtered_df["cgpa"].mean()
    avg_package = placed_df["package_lpa"].mean() if not placed_df.empty else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Students", f"{total_students}")
    col2.metric("Placement Rate", f"{placement_rate:.1f}%")
    col3.metric("Average CGPA", f"{avg_cgpa:.2f}")
    col4.metric("Avg Package (Placed)", f"{avg_package:.2f} LPA")

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Placement Breakdown by Department")
        plot_df = filtered_df.copy()
        plot_df["Status"] = plot_df["placed"].map({1: "Placed", 0: "Not Placed"})
        dept_chart = (
            alt.Chart(plot_df)
            .mark_bar()
            .encode(
                x=alt.X("department:N", title="Department", sort="-y"),
                y=alt.Y("count():Q", title="Number of Students"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(domain=["Placed", "Not Placed"], range=["#2e7d32", "#c62828"]),
                ),
                tooltip=["department:N", "Status:N", "count():Q"],
            )
            .properties(height=340)
        )
        st.altair_chart(dept_chart, width="stretch")

    with chart_col2:
        st.subheader("CGPA vs Salary Package (Placed Students)")
        if placed_df.empty:
            st.info("No placed students in the current filter selection.")
        else:
            scatter = (
                alt.Chart(placed_df)
                .mark_circle(opacity=0.8)
                .encode(
                    x=alt.X("cgpa:Q", title="CGPA", scale=alt.Scale(zero=False)),
                    y=alt.Y("package_lpa:Q", title="Package (LPA)"),
                    size=alt.Size("internships:Q", title="Internships", scale=alt.Scale(range=[50, 300])),
                    color=alt.Color("department:N", title="Department"),
                    tooltip=[
                        "department:N",
                        "cgpa:Q",
                        "internships:Q",
                        "coding_score:Q",
                        "package_lpa:Q",
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(scatter, width="stretch")

    st.subheader("Skill Comparison: Placed vs Not Placed")
    skill_summary = (
        filtered_df.assign(Status=filtered_df["placed"].map({1: "Placed", 0: "Not Placed"}))
        .groupby("Status")[["coding_score", "communication_score"]]
        .mean()
        .reset_index()
        .melt(id_vars="Status", var_name="Skill", value_name="Average Score")
    )
    skill_chart = (
        alt.Chart(skill_summary)
        .mark_bar()
        .encode(
            x=alt.X("Skill:N", title="Assessment Area"),
            y=alt.Y("Average Score:Q", title="Average Score (0-100)"),
            color="Status:N",
            xOffset="Status:N",
            tooltip=["Status:N", "Skill:N", alt.Tooltip("Average Score:Q", format=".1f")],
        )
        .properties(height=300)
    )
    st.altair_chart(skill_chart, width="stretch")


def render_predictor_tab(models: TrainedModels) -> None:
    """Render the interactive ML placement and package prediction form."""
    st.subheader("Predict Student Placement & Estimated Package")
    st.write("Enter a student's academic and skill profile to run the trained Random Forest models.")

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            department = st.selectbox("Department", options=DEPARTMENTS)
            cgpa = st.slider("CGPA", min_value=5.0, max_value=10.0, value=7.8, step=0.1)
            internships = st.number_input("Internships Completed", min_value=0, max_value=10, value=1)
            projects = st.number_input("Academic / Personal Projects", min_value=0, max_value=20, value=3)
        with c2:
            certifications = st.number_input("Certifications", min_value=0, max_value=15, value=2)
            coding_score = st.slider("Coding / Technical Score", min_value=0, max_value=100, value=74)
            communication_score = st.slider("Communication Score", min_value=0, max_value=100, value=76)
            backlogs = st.number_input("Active Backlogs", min_value=0, max_value=10, value=0)

        submitted = st.form_submit_button("Predict Placement Outcome", type="primary")

    if submitted:
        student_input = {
            "department": department,
            "cgpa": float(cgpa),
            "internships": int(internships),
            "projects": int(projects),
            "certifications": int(certifications),
            "coding_score": float(coding_score),
            "communication_score": float(communication_score),
            "backlogs": int(backlogs),
        }
        result = predict_student(models, student_input)
        prob_pct = result["placement_probability"] * 100

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            if result["placed"]:
                st.success(f"Prediction: **Likely Placed** ({prob_pct:.1f}% probability)")
            else:
                st.warning(f"Prediction: **At Risk / Needs Preparation** ({prob_pct:.1f}% probability)")
            st.progress(min(max(result["placement_probability"], 0.0), 1.0))

        with res_col2:
            if result["placed"]:
                st.metric("Estimated Starting Package", f"{result['estimated_package_lpa']:.2f} LPA")
            else:
                st.metric("Estimated Starting Package", "N/A (Focus on Placement Readiness)")

        st.subheader("Personalized Action Plan")
        for tip in result["recommendations"]:
            st.write(f"- {tip}")


def render_model_insights_tab(models: TrainedModels) -> None:
    """Render evaluation metrics, feature importance, and confusion matrix."""
    st.subheader("Model Evaluation Summary")
    m = models.metrics

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
    c2.metric("Precision", f"{m['precision'] * 100:.1f}%")
    c3.metric("Recall", f"{m['recall'] * 100:.1f}%")
    c4.metric("F1 Score", f"{m['f1'] * 100:.1f}%")
    c5.metric("Package R²", f"{m['package_r2']:.2f}")

    st.caption(
        f"Evaluated on an 80/20 train-test split ({m['train_samples']} training samples, "
        f"{m['test_samples']} test samples)."
    )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Feature Importance (Placement Classifier)")
        imp_chart = (
            alt.Chart(models.feature_importance)
            .mark_bar(color="#1f77b4")
            .encode(
                x=alt.X("importance:Q", title="Relative Importance"),
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                tooltip=["feature:N", alt.Tooltip("importance:Q", format=".3f")],
            )
            .properties(height=360)
        )
        st.altair_chart(imp_chart, width="stretch")

    with col_right:
        st.subheader("Confusion Matrix")
        st.dataframe(models.confusion_matrix_df, width="stretch")
        st.info(
            "The Random Forest Classifier predicts placement eligibility, while a separate "
            "Random Forest Regressor estimates salary packages using placed student records."
        )


def render_explorer_tab(filtered_df: pd.DataFrame) -> None:
    """Render searchable dataset explorer and CSV download."""
    st.subheader("Dataset Explorer")
    search_dept = st.text_input("Quick search by Student ID or Department", value="").strip().lower()

    view_df = filtered_df
    if search_dept:
        id_match = (
            view_df["student_id"].astype(str).str.lower().str.contains(search_dept)
            if "student_id" in view_df.columns
            else pd.Series(False, index=view_df.index)
        )
        dept_match = view_df["department"].astype(str).str.lower().str.contains(search_dept)
        view_df = view_df[id_match | dept_match]

    st.dataframe(view_df, width="stretch", height=380)

    csv_bytes = view_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="filtered_student_placements.csv",
        mime="text/csv",
    )

    with st.expander("Statistical Summary"):
        st.dataframe(view_df.describe().round(2), width="stretch")


def main() -> None:
    """Entry point for the Streamlit application."""
    st.title("🎓 Student Placement Analytics & Predictor")
    st.markdown(
        "Interactive Machine Learning dashboard to analyze placement trends, evaluate "
        "student readiness, and predict salary packages."
    )

    base_df = load_dataset()
    active_df, filtered_df = render_sidebar(base_df)
    models = get_trained_models(active_df.to_json(orient="split"))

    tab_overview, tab_predict, tab_insights, tab_data = st.tabs(
        ["📊 Overview & EDA", "🤖 Placement Predictor", "📈 Model Insights", "🗂️ Data Explorer"]
    )

    with tab_overview:
        render_overview_tab(filtered_df)
    with tab_predict:
        render_predictor_tab(models)
    with tab_insights:
        render_model_insights_tab(models)
    with tab_data:
        render_explorer_tab(filtered_df)


if __name__ == "__main__":
    main()
