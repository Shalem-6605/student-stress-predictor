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
        padding-top: 2rem;
        max-width: 1200px;
    }
    div[data-testid="stHorizontalBlock"] button {
        width: 100%;
        border-radius: 8px;
        font-weight: 500;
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
    st.error(f"Application initialization error: stress_model_pipeline.joblib could not be loaded. ({e})")
    st.stop()

if "active_page" not in st.session_state:
    st.session_state.active_page = "Stress Assessment"

# ==========================================
# TOP HEADER BAR (Title Left + Nav Buttons Right)
# ==========================================
header_left, nav_btn1, nav_btn2 = st.columns([6.2, 1.4, 1.5], vertical_alignment="center")

with header_left:
    st.markdown("## 🎓 Student Stress Level Self-Assessment")
    st.caption("Academic and lifestyle stress screening powered by Multinomial Logistic Regression.")

with nav_btn1:
    if st.session_state.active_page == "About the Model":
        if st.button("📝 Assessment", use_container_width=True):
            st.session_state.active_page = "Stress Assessment"
            st.rerun()
    else:
        if st.button("📊 About the Model", use_container_width=True):
            st.session_state.active_page = "About the Model"
            st.rerun()

with nav_btn2:
    if st.session_state.active_page == "Group Members":
        if st.button("📝 Assessment", use_container_width=True):
            st.session_state.active_page = "Stress Assessment"
            st.rerun()
    else:
        if st.button("👥 Group Members", use_container_width=True):
            st.session_state.active_page = "Group Members"
            st.rerun()

st.divider()

# ==========================================
# PAGE 1: STRESS ASSESSMENT
# ==========================================
if st.session_state.active_page == "Stress Assessment":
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
            st.info("Tip: Sleep duration, weekly deadlines, and financial worry carry the strongest influence in the model.")

        submitted = st.form_submit_button("Analyze Stress Level", type="primary", use_container_width=True)

    if submitted:
        try:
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
                "deadlines_per_unit": float(deadlines_this_week) / float(units_enrolled)
            }])

            pred_class = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            classes = list(model.classes_)
            prob_dict = dict(zip(classes, probs))

            st.subheader("Prediction Result")
            if pred_class == "Low":
                st.success(f"**Estimated Stress Level: LOW** (Confidence: {prob_dict['Low']:.1%})")
                st.write("Your current sleep duration, academic workload, and support indicators suggest a balanced and manageable stress profile.")
            elif pred_class == "Moderate":
                st.warning(f"**Estimated Stress Level: MODERATE** (Confidence: {prob_dict['Moderate']:.1%})")
                st.write("You are experiencing noticeable academic or lifestyle strain. Consider pacing your upcoming deadlines and prioritizing consistent rest.")
            else:
                st.error(f"**Estimated Stress Level: HIGH** (Confidence: {prob_dict['High']:.1%})")
                st.write("Multiple indicators point toward elevated stress. Seeking peer or counselor support and adjusting daily habits is recommended.")

            res_col1, res_col2 = st.columns(2, gap="large")
            with res_col1:
                st.write("**Class Probability Breakdown**")
                prob_df = pd.DataFrame({
                    "Stress Level": ["Low", "Moderate", "High"],
                    "Probability": [prob_dict["Low"], prob_dict["Moderate"], prob_dict["High"]]
                })
                st.bar_chart(prob_df.set_index("Stress Level"))

            with res_col2:
                prep = model.named_steps["prep"]
                clf = model.named_steps["clf"]
                x_transformed = prep.transform(input_df)[0]
                class_idx = classes.index(pred_class)
                contributions = x_transformed * clf.coef_[class_idx]

                contrib_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Contribution": contributions
                }).sort_values(by="Contribution", ascending=False)

                st.write(f"**Top Factors Driving '{pred_class}' Stress**")
                for _, row in contrib_df.head(3).iterrows():
                    st.write(f"- **{row['Feature']}** (impact score: `{row['Contribution']:+.2f}`)")

        except Exception:
            st.error("Unable to process your inputs. Please verify all fields contain valid values within the allowed ranges.")

    st.caption("⚠️ Disclaimer: Predictions are generated from a synthetic course dataset for educational purposes only and do not constitute medical, clinical, or psychological advice.")

# ==========================================
# PAGE 2: ABOUT THE MODEL
# ==========================================
elif st.session_state.active_page == "About the Model":
    st.subheader("📊 About the Model")
    st.markdown(f"""
    ### Algorithm & Preprocessing Pipeline
    * **Selected Algorithm:** Multinomial Logistic Regression (`C=1.0`), selected over Decision Tree, Support Vector Machine (SVM), and k-Nearest Neighbors (k-NN) based on 5-fold stratified cross-validation and held-out test performance.
    * **Preprocessing:** `KNNImputer(n_neighbors=7)` for missing physiological and exercise values, `StandardScaler` normalization for numerical predictors, and `OneHotEncoder(drop="first")` for `sex`.
    * **Engineered Feature:** `deadlines_per_unit` (`deadlines_this_week / units_enrolled`).

    ### Held-Out Test Set Performance (n = 440)
    """)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{metrics['Test Accuracy']:.1%}")
    m2.metric("Macro F1-Score", f"{metrics['Test Macro F1']:.3f}")
    m3.metric("Macro ROC-AUC", f"{metrics['Test Macro ROC-AUC']:.3f}")
    m4.metric("Macro Recall", f"{metrics['Test Macro Recall']:.3f}")

    st.markdown("""
    ### Dataset Source & Ethical Disclaimer
    * **Dataset:** Course Synthetic Dataset **S5** (`S5_student_stress_level.csv`, 2,200 simulated student records).
    * **Educational Use Disclaimer:** Predictions are strictly for **educational self-awareness and demonstration purposes only** and must not be used for real academic, medical, or psychological decisions.
    * **Data Privacy (RA 10173):** No user-submitted inputs are stored, logged, or transmitted by this application.
    """)

# ==========================================
# PAGE 3: GROUP MEMBERS
# ==========================================
elif st.session_state.active_page == "Group Members":
    st.subheader("👥 Project Team & Contributions")
    st.write("Developed for the Final Machine Learning Model Development and Deployment Project.")

    members_df = pd.DataFrame([
        {
            "Member Name": "Hannah Shalmmy Esmael",
            "Assigned Role": "Project Leader, Repository Lead & Deployment Lead",
        },
        {
            "Member Name": "Kurt Chester Jalandoni",
            "Assigned Role": "Model Development, Training & Deployment Co-Lead",
        },
        {
            "Member Name": "Rinamae Germanilo",
            "Assigned Role": "EDA & Preprocessing Lead",
        },
        {
            "Member Name": "Gelyn Socoral",
            "Assigned Role": "Evaluation & Interpretability Lead",
        },
        {
            "Member Name": "Jolene Acse",
            "Assigned Role": "Technical Requirements & Documentation Lead",
        },
    ])
    st.table(members_df)
