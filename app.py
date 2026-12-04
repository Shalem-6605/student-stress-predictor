import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Stress Level Assessment",
    page_icon="🎓",
    layout="wide"
)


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

if "page" not in st.session_state:
    st.session_state.page = "assessment"

st.title("🎓 Student Stress Level Self-Assessment")
st.write("Academic and lifestyle stress screening powered by Multinomial Logistic Regression.")

nav1, nav2, _ = st.columns([1.2, 1.2, 4])
with nav1:
    if st.button(
        "Stress Assessment",
        type="primary" if st.session_state.page == "assessment" else "secondary",
        use_container_width=True
    ):
        st.session_state.page = "assessment"
        st.rerun()

with nav2:
    if st.button(
        "About the Model",
        type="primary" if st.session_state.page == "about" else "secondary",
        use_container_width=True
    ):
        st.session_state.page = "about"
        st.rerun()

st.divider()

if st.session_state.page == "assessment":
    with st.form("stress_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Academic Profile")
            age = st.number_input("Age (years)", min_value=16, max_value=60, value=21, step=1)
            sex = st.selectbox("Sex", ["Female", "Male"])
            units_enrolled = st.number_input("Units Enrolled", min_value=1, max_value=36, value=21, step=1)
            current_gwa = st.number_input("Current GWA (1.00 = Best, 5.00 = Lowest)", min_value=1.00, max_value=5.00, value=1.85, step=0.05)
            deadlines_this_week = st.number_input("Deadlines This Week", min_value=0, max_value=30, value=3, step=1)

        with c2:
            st.subheader("Daily Habits & Health")
            sleep_hours = st.number_input("Sleep Hours / Night", min_value=0.0, max_value=16.0, value=6.5, step=0.5)
            resting_heart_rate = st.number_input("Resting Heart Rate (bpm)", min_value=40, max_value=160, value=78, step=1)
            daily_screen_time_hrs = st.number_input("Daily Screen Time (hrs)", min_value=0.0, max_value=24.0, value=6.0, step=0.5)
            weekly_exercise_min = st.number_input("Weekly Exercise (mins)", min_value=0, max_value=1500, value=60, step=10)
            caffeine_cups_per_day = st.number_input("Caffeine (cups / day)", min_value=0, max_value=15, value=2, step=1)

        with c3:
            st.subheader("Support & Well-Being")
            social_support = st.slider("Social Support (1 = Isolated, 5 = Strong)", 1, 5, 3)
            financial_worry = st.slider("Financial Worry (1 = None, 5 = Severe)", 1, 5, 3)
            st.info("Tip: Sleep duration, weekly deadlines, and financial worry carry the strongest influence in the model.")

        submitted = st.form_submit_button("Analyze Stress Level", type="primary", use_container_width=True)

    if submitted:
        try:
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
                st.success(f"Estimated Stress Level: LOW (Confidence: {prob_dict['Low']:.1%}) — Your sleep schedule, academic load, and support network reflect a balanced stress state.")
            elif pred_class == "Moderate":
                st.warning(f"Estimated Stress Level: MODERATE (Confidence: {prob_dict['Moderate']:.1%}) — You are carrying noticeable academic or lifestyle strain. Pacing deadlines and protecting sleep can help.")
            else:
                st.error(f"Estimated Stress Level: HIGH (Confidence: {prob_dict['High']:.1%}) — Multiple indicators suggest high stress load. Prioritize rest, break tasks into smaller blocks, and seek support.")

            res_left, res_right = st.columns(2)

            with res_left:
                st.subheader("Class Probability Breakdown")
                for label in ["Low", "Moderate", "High"]:
                    pct = prob_dict[label]
                    st.write(f"{label} Stress: {pct:.1%}")
                    st.progress(float(pct))

            with res_right:
                st.subheader(f"Top Factors Driving '{pred_class}' Stress")
                prep = model.named_steps["prep"]
                clf = model.named_steps["clf"]
                x_transformed = prep.transform(input_df)[0]
                class_idx = classes.index(pred_class)
                contributions = x_transformed * clf.coef_[class_idx]

                readable_names = {
                    "age": "Age",
                    "units_enrolled": "Units Enrolled",
                    "current_gwa": "Current GWA",
                    "sleep_hours": "Sleep Hours",
                    "resting_heart_rate": "Resting Heart Rate",
                    "daily_screen_time_hrs": "Daily Screen Time",
                    "weekly_exercise_min": "Weekly Exercise",
                    "deadlines_this_week": "Deadlines This Week",
                    "caffeine_cups_per_day": "Caffeine Intake",
                    "social_support_1to5": "Social Support",
                    "financial_worry_1to5": "Financial Worry",
                    "sleep_deficit": "Sleep Deficit (<8 hrs)",
                    "academic_load_ratio": "Deadline-to-Units Ratio",
                    "sex_Male": "Sex (Male)"
                }

                contrib_df = pd.DataFrame({
                    "Feature": [readable_names.get(f, f) for f in feature_names],
                    "Impact Score": contributions.round(3)
                }).sort_values(by="Impact Score", ascending=False).head(4)

                st.dataframe(contrib_df, hide_index=True, use_container_width=True)

        except Exception as e:
            st.error(f"Unable to process inputs. Please verify all values are within valid ranges. ({e})")

    st.caption("Disclaimer: Predictions are generated from synthetic course dataset S5 for educational demonstration purposes only and do not constitute clinical or psychological advice.")

elif st.session_state.page == "about":
    st.subheader("Held-Out Test Set Performance (n = 440)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{metrics['Test Accuracy']:.1%}")
    m2.metric("Macro F1-Score", f"{metrics['Test Macro F1']:.3f}")
    m3.metric("Macro ROC-AUC", f"{metrics['Test Macro ROC-AUC']:.3f}")
    m4.metric("Macro Recall", f"{metrics['Test Macro Recall']:.3f}")

    st.divider()

    st.subheader("Model Architecture & Preprocessing")
    st.markdown("""
    - **Selected Algorithm:** Multinomial Logistic Regression ($C=1.0$), selected over Decision Tree (baseline), Support Vector Machine (SVM), and k-Nearest Neighbors (k-NN) using 5-fold stratified cross-validation.
    - **Preprocessing:** Median imputation for missing physiological and exercise values, `StandardScaler` normalization, and `OneHotEncoder` for categorical encoding.
    - **Engineered Features:** `sleep_deficit` (hours below 8.0 hrs/night) and `academic_load_ratio` (`deadlines_this_week / units_enrolled`).
    """)

    st.subheader("Dataset & Ethical Compliance (RA 10173)")
    st.markdown("""
    - **Dataset Source:** Course Synthetic Dataset S5 (`S5_student_stress_level.csv`, 2,200 simulated student records).
    - **Educational Disclaimer:** Because this model was trained on synthetic course data, predictions are strictly for educational self-awareness and demonstration purposes only and must not be used for real academic, medical, or psychological decisions.
    - **Data Privacy:** No user inputs are stored, logged, or shared.
    """)
