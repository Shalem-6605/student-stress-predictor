import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Stress Level Self-Assessment",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    div[data-testid="stHorizontalBlock"] button {
        width: 100%;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    return joblib.load("stress_model_pipeline.joblib")

try:
    artifact = load_artifact()
    model = artifact["pipeline"]
    feature_names = artifact["feature_names"]
    metrics = artifact["metrics"]
except Exception as e:
    st.error(f"Application initialization error: `stress_model_pipeline.joblib` could not be loaded. ({e})")
    st.stop()

if "active_view" not in st.session_state:
    st.session_state.active_view = "assessment"

# ==========================================
# TOP HEADER BAR WITH TOP-RIGHT NAVIGATION
# ==========================================
header_left, header_right = st.columns([3.0, 2.0], vertical_alignment="center")

with header_left:
    st.title("🎓 Student Stress Level Self-Assessment")
    st.caption("Academic and lifestyle stress screening powered by Multinomial Logistic Regression.")

with header_right:
    nav1, nav2, nav3 = st.columns(3)
    with nav1:
        if st.button(
            "📝 Assessment",
            type="primary" if st.session_state.active_view == "assessment" else "secondary",
            use_container_width=True
        ):
            st.session_state.active_view = "assessment"
            st.rerun()
    with nav2:
        if st.button(
            "📊 About the Model",
            type="primary" if st.session_state.active_view == "about" else "secondary",
            use_container_width=True
        ):
            st.session_state.active_view = "about"
            st.rerun()
    with nav3:
        if st.button(
            "👥 Group Members",
            type="primary" if st.session_state.active_view == "members" else "secondary",
            use_container_width=True
        ):
            st.session_state.active_view = "members"
            st.rerun()

st.divider()

# ==========================================
# VIEW 1: STRESS ASSESSMENT
# ==========================================
if st.session_state.active_view == "assessment":
    with st.form("stress_assessment_form"):
        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.subheader("Academic Profile")
            age = st.number_input("Age (years)", min_value=16, max_value=60, value=21, step=1)
            sex = st.selectbox("Sex", ["Female", "Male"])
            units_enrolled = st.number_input("Units Enrolled", min_value=1, max_value=36, value=21, step=1)
            current_gwa = st.number_input(
                "Current GWA (1.00 = Best, 5.00 = Lowest)",
                min_value=1.00, max_value=5.00, value=1.85, step=0.05
            )
            deadlines_this_week = st.number_input("Deadlines This Week", min_value=0, max_value=30, value=3, step=1)

        with col2:
            st.subheader("Daily Habits & Health")
            sleep_hours = st.number_input("Sleep Hours / Night", min_value=0.0, max_value=16.0, value=6.50, step=0.50)
            resting_heart_rate = st.number_input("Resting Heart Rate (bpm)", min_value=40, max_value=160, value=78, step=1)
            daily_screen_time_hrs = st.number_input("Daily Screen Time (hrs)", min_value=0.0, max_value=24.0, value=6.00, step=0.50)
            weekly_exercise_min = st.number_input("Weekly Exercise (mins)", min_value=0, max_value=1500, value=60, step=10)
            caffeine_cups_per_day = st.number_input("Caffeine (cups / day)", min_value=0, max_value=15, value=2, step=1)

        with col3:
            st.subheader("Support & Well-Being")
            social_support = st.slider("Social Support (1 = Isolated, 5 = Strong)", 1, 5, 3)
            financial_worry = st.slider("Financial Worry (1 = None, 5 = Severe)", 1, 5, 3)
            st.info(
                "Tip: Sleep duration, weekly deadlines, and financial worry carry the strongest "
                "influence in the model."
            )

        submitted = st.form_submit_button("Analyze Stress Level", type="primary", use_container_width=True)

    if submitted:
        try:
            # Build dictionary with all possible raw + engineered features
            all_inputs = {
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
                "deadlines_per_unit": float(deadlines_this_week) / float(units_enrolled),
                "sleep_deficit": max(0.0, 8.0 - float(sleep_hours)),
                "academic_load_ratio": float(deadlines_this_week) / float(units_enrolled)
            }

            # Automatically match the exact columns expected by the saved .joblib pipeline
            if hasattr(model, "feature_names_in_"):
                expected_cols = list(model.feature_names_in_)
                input_df = pd.DataFrame([{col: all_inputs[col] for col in expected_cols}])
            else:
                input_df = pd.DataFrame([all_inputs])

            pred_class = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            classes = list(model.classes_)
            prob_dict = dict(zip(classes, probs))

            st.subheader("Prediction Result")
            res_col1, res_col2 = st.columns([1.2, 1], gap="large")

            with res_col1:
                if pred_class == "Low":
                    st.success(f"### Estimated Stress Level: LOW ({prob_dict['Low']:.1%} confidence)")
                    st.write(
                        "Your current sleep duration, academic workload, and support indicators suggest "
                        "a balanced and manageable stress profile."
                    )
                elif pred_class == "Moderate":
                    st.warning(f"### Estimated Stress Level: MODERATE ({prob_dict['Moderate']:.1%} confidence)")
                    st.write(
                        "You are experiencing noticeable academic or lifestyle strain. Consider pacing your "
                        "upcoming deadlines and prioritizing consistent rest."
                    )
                else:
                    st.error(f"### Estimated Stress Level: HIGH ({prob_dict['High']:.1%} confidence)")
                    st.write(
                        "Multiple academic, physiological, or psychosocial indicators point toward elevated stress. "
                        "Seeking peer/counselor support and adjusting daily habits is strongly encouraged."
                    )

                prep = model.named_steps["prep"]
                clf = model.named_steps["clf"]
                x_transformed = prep.transform(input_df)[0]
                class_idx = classes.index(pred_class)
                contributions = x_transformed * clf.coef_[class_idx]

                # Match length safely between transformed features and feature_names
                safe_names = feature_names if len(feature_names) == len(contributions) else [f"Feature {i+1}" for i in range(len(contributions))]
                contrib_df = pd.DataFrame({
                    "Feature": safe_names,
                    "Contribution": contributions
                }).sort_values(by="Contribution", ascending=False)

                st.write(f"**Top Contributing Factors for '{pred_class}' Stress:**")
                for _, row in contrib_df.head(3).iterrows():
                    st.write(f"- **{row['Feature']}** (impact score: `{row['Contribution']:+.2f}`)")

            with res_col2:
                st.write("**Class Probability Breakdown:**")
                prob_df = pd.DataFrame({
                    "Stress Level": ["Low", "Moderate", "High"],
                    "Probability": [prob_dict["Low"], prob_dict["Moderate"], prob_dict["High"]]
                })
                st.bar_chart(prob_df.set_index("Stress Level"))

        except Exception as err:
            st.error(
                f"An unexpected error occurred while processing your input ({err}). "
                "Please verify that all fields contain valid values within the allowed ranges."
            )

    st.caption(
        "⚠️ Disclaimer: Predictions are generated from a synthetic course dataset (`S5_student_stress_level.csv`) "
        "for educational purposes only and do not constitute medical, clinical, or psychological advice."
    )

# ==========================================
# VIEW 2: ABOUT THE MODEL
# ==========================================
elif st.session_state.active_view == "about":
    st.subheader("📊 About the Model")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{metrics['Test Accuracy']:.1%}")
    m2.metric("Macro F1-Score", f"{metrics['Test Macro F1']:.3f}")
    m3.metric("Macro ROC-AUC", f"{metrics['Test Macro ROC-AUC']:.3f}")
    m4.metric("Macro Recall", f"{metrics['Test Macro Recall']:.3f}")

    st.markdown("""
    ### Algorithm & Preprocessing Pipeline
    * **Selected Algorithm:** Multinomial Logistic Regression (`C=1.0`), selected over Decision Tree (baseline), Support Vector Machine (SVM), and k-Nearest Neighbors (k-NN) based on 5-fold stratified cross-validation and held-out test performance.
    * **Preprocessing Pipeline:** `KNNImputer(n_neighbors=7)` for missing physiological and exercise values, `StandardScaler` normalization for numerical predictors, and `OneHotEncoder(drop="first")` for `sex`.
    * **Engineered Feature:** `deadlines_per_unit` (`deadlines_this_week / units_enrolled`) to capture weekly workload intensity per enrolled unit.

    ### Dataset Source & Ethical Disclaimer
    * **Dataset:** Course Synthetic Dataset **S5** (`S5_student_stress_level.csv`, 2,200 simulated student records across 14 variables).
    * **Educational Use Disclaimer:** Because this model was trained on synthetic data created for academic modeling, all predictions are strictly for **educational self-awareness and demonstration purposes only** and must not be used for real academic, medical, or psychological decisions.
    * **Data Privacy (RA 10173):** In compliance with the Data Privacy Act of 2012, this application processes inputs transiently in memory and does not collect, store, or log any user-submitted data.
    """)

# ==========================================
# VIEW 3: GROUP MEMBERS
# ==========================================
elif st.session_state.active_view == "members":
    st.subheader("👥 Group Members & Contributions")
    st.write("Bachelor of Science in Computer Science (BSCS 4B) — Iloilo Science and Technology University (ISAT U)")

    st.markdown("""
    | Member Name | Role | Assigned Responsibilities |
    | :--- | :--- | :--- |
    | **Hannah Shalmmy Esmael** | Project Leader, Repository Lead & Deployment | Project coordination, GitHub repository management, and web app deployment on Render. |
    | **Kurt Chester Jalandoni** | Model Development, Training & Deployment | Model development, training, hyperparameter tuning, and Render deployment. |
    | **Rinamae Germanilo** | EDA & Preprocessing | Exploratory data analysis (EDA) and data preprocessing. |
    | **Gelyn Socoral** | Evaluation & Interpretability | Model evaluation metrics and feature interpretability. |
    | **Jolene Acse** | Technical & Documentation | Technical documentation and IMRaD report compilation. |
    """)
