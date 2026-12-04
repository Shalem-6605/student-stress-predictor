import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Student Stress Level Assessment",
    page_icon="🎓",
    layout="centered"
)

@st.cache_resource
def load_artifact():
    return joblib.load("stress_model_pipeline.joblib")

try:
    artifact = load_artifact()
    model = artifact["pipeline"]
    feature_names = artifact["feature_names"]
    metrics = artifact["metrics"]
except Exception:
    st.error(
        "Application initialization error: The trained model file (`stress_model_pipeline.joblib`) "
        "could not be loaded. Please ensure `training.ipynb` has been executed and the model file is in the root directory."
    )
    st.stop()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select a Page", ["Stress Assessment", "About the Model"])

# ==========================================
# PAGE 1: STRESS ASSESSMENT
# ==========================================
if page == "Stress Assessment":
    st.title("🎓 Student Stress Level Self-Assessment")
    st.write(
        "Complete the form below with your current academic, lifestyle, and support details "
        "to estimate your stress level."
    )

    with st.form("stress_assessment_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age (years)", min_value=16, max_value=60, value=20, step=1)
            sex = st.selectbox("Sex", ["Female", "Male"])
            units_enrolled = st.number_input("Units Enrolled", min_value=1, max_value=36, value=21, step=1)
            current_gwa = st.number_input(
                "Current GWA (1.00 = Highest, 5.00 = Lowest)",
                min_value=1.00, max_value=5.00, value=1.85, step=0.05
            )
            sleep_hours = st.number_input(
                "Average Sleep (hours/night)",
                min_value=0.0, max_value=16.0, value=6.5, step=0.5
            )
            resting_heart_rate = st.number_input(
                "Resting Heart Rate (bpm)",
                min_value=40, max_value=160, value=78, step=1
            )

        with col2:
            daily_screen_time_hrs = st.number_input(
                "Daily Screen Time (hours)",
                min_value=0.0, max_value=24.0, value=6.0, step=0.5
            )
            weekly_exercise_min = st.number_input(
                "Weekly Exercise (minutes)",
                min_value=0, max_value=1500, value=90, step=10
            )
            deadlines_this_week = st.number_input(
                "Deadlines This Week",
                min_value=0, max_value=30, value=3, step=1
            )
            caffeine_cups_per_day = st.number_input(
                "Caffeine Intake (cups/day)",
                min_value=0, max_value=15, value=2, step=1
            )
            social_support = st.slider("Social Support (1 = Very Low, 5 = Very High)", 1, 5, 3)
            financial_worry = st.slider("Financial Worry (1 = None, 5 = Extreme)", 1, 5, 3)

        submitted = st.form_submit_button("Predict Stress Level")

    if submitted:
        try:
            # Compute engineered features matching training.ipynb
            sleep_deficit = max(0.0, 8.0 - float(sleep_hours))
            academic_load_ratio = float(deadlines_this_week) / float(units_enrolled)

            input_df = pd.DataFrame([{
                "age": age,
                "sex": sex,
                "units_enrolled": units_enrolled,
                "current_gwa": current_gwa,
                "sleep_hours": sleep_hours,
                "resting_heart_rate": resting_heart_rate,
                "daily_screen_time_hrs": daily_screen_time_hrs,
                "weekly_exercise_min": weekly_exercise_min,
                "deadlines_this_week": deadlines_this_week,
                "caffeine_cups_per_day": caffeine_cups_per_day,
                "social_support_1to5": social_support,
                "financial_worry_1to5": financial_worry,
                "sleep_deficit": sleep_deficit,
                "academic_load_ratio": academic_load_ratio
            }])

            pred_class = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            classes = list(model.classes_)
            prob_dict = dict(zip(classes, probs))

            st.subheader("Prediction Result")
            if pred_class == "Low":
                st.success(f"**Estimated Stress Level: LOW** (Confidence: {prob_dict['Low']:.1%})")
                st.write(
                    "Your current sleep duration, academic workload, and support indicators suggest "
                    "a balanced and manageable stress profile."
                )
            elif pred_class == "Moderate":
                st.warning(f"**Estimated Stress Level: MODERATE** (Confidence: {prob_dict['Moderate']:.1%})")
                st.write(
                    "You are experiencing noticeable academic or lifestyle strain. Consider pacing your "
                    "upcoming deadlines and prioritizing consistent rest."
                )
            else:
                st.error(f"**Estimated Stress Level: HIGH** (Confidence: {prob_dict['High']:.1%})")
                st.write(
                    "Multiple academic, physiological, or psychosocial indicators point toward elevated stress. "
                    "Seeking peer/counselor support and adjusting daily habits is strongly encouraged."
                )

            # Probability distribution chart
            st.write("**Class Probability Breakdown:**")
            prob_df = pd.DataFrame({
                "Stress Level": ["Low", "Moderate", "High"],
                "Probability": [prob_dict["Low"], prob_dict["Moderate"], prob_dict["High"]]
            })
            st.bar_chart(prob_df.set_index("Stress Level"))

            # Local feature explanation (scaled inputs * predicted class coefficients)
            prep = model.named_steps["prep"]
            clf = model.named_steps["clf"]
            x_transformed = prep.transform(input_df)[0]
            class_idx = classes.index(pred_class)
            contributions = x_transformed * clf.coef_[class_idx]

            contrib_df = pd.DataFrame({
                "Feature": feature_names,
                "Contribution": contributions
            }).sort_values(by="Contribution", ascending=False)

            st.subheader(f"Top Factors Contributing to '{pred_class}' Stress")
            top_factors = contrib_df.head(3)
            for _, row in top_factors.iterrows():
                st.write(f"- **{row['Feature']}** (impact score: `{row['Contribution']:+.2f}`)")

        except Exception:
            st.error(
                "An unexpected error occurred while processing your input. "
                "Please double-check that all fields contain valid values within the allowed ranges."
            )

    st.caption(
        "⚠️ Disclaimer: Predictions are generated from a synthetic course dataset for educational "
        "purposes only and do not constitute medical, clinical, or psychological advice."
    )

# ==========================================
# PAGE 2: ABOUT THE MODEL
# ==========================================
elif page == "About the Model":
    st.title("ℹ️ About the Model")
    st.markdown(f"""
    ### Algorithm & Preprocessing Pipeline
    * **Selected Algorithm:** Multinomial Logistic Regression (`C=1.0`), chosen over Decision Tree (baseline), Support Vector Machine (SVM), and k-Nearest Neighbors (k-NN) based on 5-fold stratified cross-validation and held-out test results.
    * **Preprocessing Pipeline:** Median imputation for missing physiological/exercise values, `StandardScaler` normalization for numerical features, and `OneHotEncoder` for categorical variables.
    * **Engineered Features:** `sleep_deficit` (hours below 8.0 hours of sleep) and `academic_load_ratio` (`deadlines_this_week / units_enrolled`).

    ### Held-Out Test Set Performance (20% Split, n = 440)
    * **Test Accuracy:** `{metrics['Test Accuracy']:.2%}`
    * **Macro F1-Score:** `{metrics['Test Macro F1']:.4f}`
    * **Macro Precision:** `{metrics['Test Macro Precision']:.4f}`
    * **Macro Recall:** `{metrics['Test Macro Recall']:.4f}`
    * **Macro ROC-AUC:** `{metrics['Test Macro ROC-AUC']:.4f}`

    ### Dataset Source & Ethical Disclaimer
    * **Dataset:** Course Synthetic Dataset **S5** (`S5_student_stress_level.csv`, 2,200 simulated student records across 14 variables).
    * **Educational Use Disclaimer:** Because this model was trained on synthetic data created for academic modeling, all predictions are strictly for **educational self-awareness and demonstration purposes only** and must not be used for real academic, medical, or psychological decisions.
    * **Data Privacy:** In compliance with the Data Privacy Act of 2012 (RA 10173), this application does not collect, store, or transmit any user-submitted inputs.
    """)
