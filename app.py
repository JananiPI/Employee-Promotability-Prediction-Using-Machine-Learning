"""
app.py
------
Streamlit web app for the Employee Promotability Prediction project.

Run locally:
    streamlit run app.py

Deploy for free on Streamlit Community Cloud - see README.md for steps.
"""

import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Employee Promotability Prediction",
    page_icon="📈",
    layout="wide",
)

# ------------------------------------------------------------------ #
# Load model + metadata (cached so it only loads once per session)
# ------------------------------------------------------------------ #
@st.cache_resource
def load_model():
    return joblib.load("model/promotability_model.pkl")


@st.cache_data
def load_meta():
    with open("model/column_meta.json") as f:
        meta = json.load(f)
    with open("model/metrics.json") as f:
        metrics = json.load(f)
    return meta, metrics


model = load_model()
meta, metrics = load_meta()

# ------------------------------------------------------------------ #
# Sidebar - project info
# ------------------------------------------------------------------ #
with st.sidebar:
    st.title("📈 About this project")
    st.markdown(
        """
        **Employee Promotability Prediction** is a machine-learning
        system that estimates the likelihood of an employee being
        promotable in the next review cycle, based on performance,
        training, attendance, and tenure data.

        **Model:** Random Forest Classifier
        **Trained on:** synthetic HR dataset (4,000 records)
        """
    )
    st.markdown("### Model performance (test set)")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    c2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    c1.metric("Precision", f"{metrics['precision']*100:.1f}%")
    c2.metric("Recall", f"{metrics['recall']*100:.1f}%")

    st.markdown("---")
    st.caption("Built for an ML internship project. All data is synthetic.")

# ------------------------------------------------------------------ #
# Main layout
# ------------------------------------------------------------------ #
st.title("🏆 Employee Promotability Prediction")
st.write(
    "Fill in the employee's details below and click **Predict** to estimate "
    "their promotability."
)

tab1, tab2 = st.tabs(["🔮 Single Prediction", "📊 Batch Prediction (CSV upload)"])

# ------------------------------------------------------------------ #
# TAB 1: Single employee prediction via form
# ------------------------------------------------------------------ #
with tab1:
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Profile")
            age = st.slider("Age", 21, 60, 30)
            department = st.selectbox("Department", meta["categorical_options"]["department"])
            region = st.selectbox("Region", meta["categorical_options"]["region"])
            education = st.selectbox("Education", meta["categorical_options"]["education"])
            years_at_company = st.slider("Years at company", 0.0, 30.0, 3.0, step=0.5)

        with col2:
            st.subheader("Performance")
            kpi_met_percent = st.slider("KPIs met (%)", 0, 100, 70)
            manager_rating = st.slider("Manager rating (1-5)", 1, 5, 3)
            last_performance_score = st.slider("Last performance score (1-5)", 1.0, 5.0, 3.4, step=0.1)
            projects_handled = st.slider("Projects handled", 0, 25, 5)
            avg_working_hours = st.slider("Avg. working hours/day", 5.0, 13.0, 8.4, step=0.1)

        with col3:
            st.subheader("Growth & conduct")
            no_of_trainings = st.slider("No. of trainings attended", 0, 10, 2)
            avg_training_score = st.slider("Avg. training score", 30, 100, 68)
            certifications = st.slider("Certifications earned", 0, 8, 1)
            attendance_percent = st.slider("Attendance (%)", 60, 100, 93)
            previous_promotions = st.slider("Previous promotions", 0, 6, 0)
            awards_won = st.selectbox("Won an award?", ["No", "Yes"])

        submitted = st.form_submit_button("🔮 Predict Promotability", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "age": age,
            "department": department,
            "region": region,
            "education": education,
            "years_at_company": years_at_company,
            "previous_promotions": previous_promotions,
            "no_of_trainings": no_of_trainings,
            "avg_training_score": avg_training_score,
            "kpi_met_percent": kpi_met_percent,
            "projects_handled": projects_handled,
            "avg_working_hours": avg_working_hours,
            "manager_rating": manager_rating,
            "attendance_percent": attendance_percent,
            "awards_won": 1 if awards_won == "Yes" else 0,
            "certifications": certifications,
            "last_performance_score": last_performance_score,
        }])

        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0][1]

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if pred == 1:
                st.success("### ✅ Promotable")
            else:
                st.error("### ❌ Not Promotable (yet)")
            st.metric("Promotability probability", f"{proba*100:.1f}%")

        with res_col2:
            st.progress(min(max(proba, 0.0), 1.0))
            if pred == 1:
                st.write(
                    "This employee shows strong indicators (KPI achievement, "
                    "manager rating, training, tenure) consistent with employees "
                    "who historically get promoted."
                )
            else:
                st.write(
                    "This employee's current profile is closer to peers who were "
                    "**not** promoted in this cycle. Consider focusing on KPI "
                    "achievement, additional training, or certifications to "
                    "improve promotability."
                )

# ------------------------------------------------------------------ #
# TAB 2: Batch prediction
# ------------------------------------------------------------------ #
with tab2:
    st.write(
        "Upload a CSV with the same columns as the training data "
        "(excluding `employee_id` and `promotable`) to score multiple "
        "employees at once."
    )
    st.caption(
        "Required columns: " + ", ".join(meta["numeric_cols"] + meta["categorical_cols"])
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        try:
            preds = model.predict(batch_df)
            probs = model.predict_proba(batch_df)[:, 1]
            batch_df["promotability_prediction"] = ["Promotable" if p == 1 else "Not Promotable" for p in preds]
            batch_df["promotability_probability"] = (probs * 100).round(1)
            st.success(f"Scored {len(batch_df)} employees.")
            st.dataframe(batch_df, use_container_width=True)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download results as CSV",
                data=csv_out,
                file_name="promotability_predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Error scoring file: {e}")

st.markdown("---")
st.caption(
    "⚠️ Disclaimer: This project uses a fully synthetic dataset for "
    "educational purposes. Predictions should not be used for real "
    "HR/promotion decisions."
)
