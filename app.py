import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Stress Level Self-Assessment",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS for polished cards, soft pink/rose-gold & indigo accents, and clean layout
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    div[data-testid="stHorizontalBlock"] button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .result-low {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(5, 150, 105, 0.06));
        border-left: 6px solid #10b981;
    }
    .result-moderate {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), rgba(217, 119, 6, 0.06));
        border-left: 6px solid #f59e0b;
    }
    .result-high {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.18), rgba(225, 29, 72, 0.06));
        border-left: 6px solid #f43f5e;
    }
    .panel-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 14px;
        padding: 1.35rem;
        margin-bottom: 1rem;
    }
    .factor-pill {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 0.65rem 1rem;
        margin-bottom: 0.55rem;
    }
    .prob-row {
        margin-bottom: 0.9rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.95rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .prob-track {
        width: 100%;
        height: 12px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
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

# Human-readable labels for feature explanations
FRIENDLY_LABELS = {
    "age": "Age",
    "sex_Male": "Sex (Male)",
    "units_enrolled": "Enrolled Academic Units",
    "current_gwa": "Current GWA",
    "sleep_hours": "Nightly Sleep Duration",
    "resting_heart_rate": "Resting Heart Rate",
    "daily_screen_time_hrs": "Daily Screen Time",
    "weekly_exercise_min": "Weekly Physical Exercise",
    "deadlines_this_week": "Weekly Deadlines",
    "caffeine_cups_per_day": "Daily Caffeine Intake",
    "social_support_1to5": "Social Support Level",
    "financial_worry_1to5": "Financial Worry Level",
    "deadlines_per_unit": "Workload Intensity (Deadlines / Unit)",
    "sleep_deficit": "Sleep Deficit (Hours Below 8h)",
    "academic_load_ratio": "Academic Load Ratio"
}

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
            st.subheader("📚 Academic Profile")
            age = st.number_input("Age (years)", min_value=16, max_value=60, value=21, step=1)
            sex = st.selectbox("Sex", ["Female", "Male"])
            units_enrolled = st.number_input("Units Enrolled", min_value=1, max_value=36, value=21, step=1)
            current_gwa = st.number_input(
                "Current GWA (1.00 = Best, 5.00 = Lowest)",
                min_value=1.00, max_value=5.00, value=1.85, step=0.05
            )
            deadlines_this_week = st.number_input("Deadlines This Week", min_value=0, max_value=30, value=3, step=1)

        with col2:
            st.subheader("🩺 Daily Habits & Health")
            sleep_hours = st.number_input("Sleep Hours / Night", min_value=0.0, max_value=16.0, value=6.50, step=0.50)
            resting_heart_rate = st.number_input("Resting Heart Rate (bpm)", min_value=40, max_value=160, value=78, step=1)
            daily_screen_time_hrs = st.number_input("Daily Screen Time (hrs)", min_value=0.0, max_value=24.0, value=6.00, step=0.50)
            weekly_exercise_min = st.number_input("Weekly Exercise (mins)", min_value=0, max_value=1500, value=60, step=10)
            caffeine_cups_per_day = st.number_input("Caffeine (cups / day)", min_value=0, max_value=15, value=2, step=1)

        with col3:
            st.subheader("💬 Support & Well-Being")
            social_support = st.slider("Social Support (1 = Isolated, 5 = Strong)", 1, 5, 3)
            financial_worry = st.slider("Financial Worry (1 = None, 5 = Severe)", 1, 5, 3)
            st.info(
                "💡 **Tip:** Sleep duration, weekly deadlines, and financial worry carry the strongest "
                "influence in the model."
            )

        submitted = st.form_submit_button("✨ Analyze Stress Level", type="primary", use_container_width=True)

    if submitted:
        try:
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

            if hasattr(model, "feature_names_in_"):
                expected_cols = list(model.feature_names_in_)
                input_df = pd.DataFrame([{col: all_inputs[col] for col in expected_cols}])
            else:
                input_df = pd.DataFrame([all_inputs])

            pred_class = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            classes = list(model.classes_)
            prob_dict = dict(zip(classes, probs))

            st.markdown("### 📋 Assessment Summary")
            res_col1, res_col2 = st.columns([1.25, 1], gap="large")

            with res_col1:
                if pred_class == "Low":
                    card_cls = "result-low"
                    badge = "🟢 LOW STRESS"
                    summary = (
                        "Your current sleep duration, academic workload, and support indicators suggest "
                        "a balanced and manageable stress profile. Keep maintaining your healthy routines!"
                    )
                elif pred_class == "Moderate":
                    card_cls = "result-moderate"
                    badge = "🟡 MODERATE STRESS"
                    summary = (
                        "You are experiencing noticeable academic or lifestyle strain. Consider pacing your "
                        "upcoming deadlines, taking short breaks, and prioritizing consistent sleep."
                    )
                else:
                    card_cls = "result-high"
                    badge = "🔴 HIGH STRESS"
                    summary = (
                        "Multiple academic, physiological, or psychosocial indicators point toward elevated stress. "
                        "Prioritizing rest, lightening non-essential tasks, and reaching out to peers or a counselor is encouraged."
                    )

                st.markdown(f"""
                <div class="result-card {card_cls}">
                    <div style="font-size: 0.85rem; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85;">
                        Predicted Stress Category
                    </div>
                    <div style="font-size: 1.85rem; font-weight: 800; margin: 0.25rem 0;">
                        {badge}
                    </div>
                    <div style="font-size: 1.05rem; font-weight: 600; margin-bottom: 0.75rem;">
                        Model Confidence: {prob_dict[pred_class]:.1%}
                    </div>
                    <div style="font-size: 0.95rem; line-height: 1.5; opacity: 0.92;">
                        {summary}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with res_col2:
                # Custom HTML/CSS progress bars (replaces st.bar_chart to avoid Altair/Python TypedDict error)
                low_p = prob_dict["Low"] * 100
                mod_p = prob_dict["Moderate"] * 100
                high_p = prob_dict["High"] * 100

                st.markdown(f"""
                <div class="panel-card">
                    <div style="font-size: 1.05rem; font-weight: 700; margin-bottom: 1rem;">
                        📊 Class Probability Breakdown
                    </div>
                    <div class="prob-row">
                        <div class="prob-header">
                            <span>🟢 Low Stress</span>
                            <span>{low_p:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: {low_p:.1f}%; background: #10b981;"></div>
                        </div>
                    </div>
                    <div class="prob-row">
                        <div class="prob-header">
                            <span>🟡 Moderate Stress</span>
                            <span>{mod_p:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: {mod_p:.1f}%; background: #f59e0b;"></div>
                        </div>
                    </div>
                    <div class="prob-row" style="margin-bottom: 0;">
                        <div class="prob-header">
                            <span>🔴 High Stress</span>
                            <span>{high_p:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: {high_p:.1f}%; background: #f43f5e;"></div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Top Contributing Factors Section
            prep = model.named_steps["prep"]
            clf = model.named_steps["clf"]
            x_transformed = prep.transform(input_df)[0]
            class_idx = classes.index(pred_class)
            contributions = x_transformed * clf.coef_[class_idx]

            safe_names = (
                feature_names
                if len(feature_names) == len(contributions)
                else [f"Feature {i+1}" for i in range(len(contributions))]
            )
            contrib_df = pd.DataFrame({
                "Feature": safe_names,
                "Contribution": contributions
            }).sort_values(by="Contribution", ascending=False)

            st.markdown(f"#### 🔍 Top Key Drivers Behind Your **{pred_class}** Stress Result")
            f_cols = st.columns(3, gap="medium")
            for idx, (_, row) in enumerate(contrib_df.head(3).iterrows()):
                readable_name = FRIENDLY_LABELS.get(row["Feature"], row["Feature"])
                with f_cols[idx]:
                    st.markdown(f"""
                    <div class="factor-pill">
                        <div>
                            <div style="font-size: 0.78rem; opacity: 0.7;">Driver #{idx + 1}</div>
                            <div style="font-weight: 700; font-size: 0.96rem;">{readable_name}</div>
                        </div>
                        <div style="font-weight: 700; color: #f472b6; font-size: 0.95rem;">
                            {row['Contribution']:+.2f}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        except Exception as err:
            st.error(
                f"An unexpected error occurred while processing your input ({err}). "
                "Please verify that all fields contain valid values within the allowed ranges."
            )

    st.divider()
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
    | **Hannah Shalmmy Esmael** | Project Leader, Repository Lead & Deployment | Project coordination, GitHub repository management, and Deployment. |
    | **Kurt Chester Jalandoni** | Model Development, Training & Deployment | Model development, training, hyperparameter tuning, and Deployment. |
    | **Rinamae Germanilo** | EDA & Preprocessing | Exploratory data analysis (EDA) and data preprocessing. |
    | **Gelyn Socoral** | Evaluation & Interpretability | Model evaluation metrics and feature interpretability. |
    | **Jolene Acse** | Technical & Documentation | Technical Report and IMRaD report compilation. |
    """)
