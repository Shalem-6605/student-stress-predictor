# Student Stress Level Assessment Using Machine Learning

A machine-learning web application built with **Scikit-Learn** and **Streamlit** that estimates a student's stress level (`Low`, `Moderate`, or `High`) based on academic workload, lifestyle habits, physiological indicators, and psychosocial well-being factors.

- **Live Deployed App (Render):** `https://student-stress-predictor-bw4n.onrender.com`
- **GitHub Repository:** `https://github.com/Shalem-6605/student-stress-predictor`
- **Program, Year & Section:** Bachelor of Science in Computer Science (BSCS 4B) — Iloilo Science and Technology University (ISAT U)

---

## Project Proposal

### 1. Project Overview and Problem Statement
Students may experience stress due to academic workload, deadlines, sleep habits, financial concerns, health-related factors, and the level of support they receive. When these factors are not recognized early, stress may affect students’ well-being and academic performance. This project proposes a machine-learning application that estimates a student’s stress level as **Low**, **Moderate**, or **High** based on selected academic, lifestyle, and well-being information. The application is intended for educational awareness and demonstration purposes only; it is not a medical tool and does not diagnose any mental-health condition.

### 2. Dataset
- **Dataset File:** `S5_student_stress_level.csv`
- **Dataset Dimensions & Task:** 2,200 simulated student records across 14 variables configured for supervised multiclass classification (`stress_level`: `Low` = 35%, `Moderate` = 40%, `High` = 25%).
- **Input Variables (12 Predictors + 1 Engineered Feature):**
  - **Demographic & Academic:** `age`, `sex`, `units_enrolled`, `current_gwa`, `deadlines_this_week`, plus the engineered workload ratio `deadlines_per_unit` (`deadlines_this_week / units_enrolled`).
  - **Daily Lifestyle & Physiological:** `sleep_hours`, `resting_heart_rate`, `daily_screen_time_hrs`, `weekly_exercise_min`, and `caffeine_cups_per_day`.
  - **Psychosocial:** `social_support_1to5` and `financial_worry_1to5`.
- **Data Quality & Preprocessing Plan:** Missing values in `resting_heart_rate` and `weekly_exercise_min` are handled using `KNNImputer(n_neighbors=7)` fitted strictly inside the training split to prevent data leakage, followed by `StandardScaler` for numerical features and `OneHotEncoder(drop="first")` for `sex`.

### 3. Target Users
- **Primary Users (College & University Students):** Undergraduate students seeking a quick, private, and non-judgmental self-assessment tool to monitor how sleep, weekly deadlines, exercise, and financial worry affect their stress profile.
- **Secondary Users (Academic Advisers & Guidance Counselors):** Student support personnel looking for an educational demonstration tool to promote awareness of preventive stress management and healthy study habits.

### 4. Planned Algorithms
To ensure objective model selection based on validation performance rather than assumption, four classic machine learning algorithms are evaluated using an **80/20 stratified train-test split** and **5-fold Stratified Cross-Validation (`GridSearchCV`, optimized for Macro F1-Score)**:
1. **Decision Tree Classifier (Baseline):** Serves as an interpretable rule-based benchmark (`max_depth`, `min_samples_split`).
2. **Multinomial Logistic Regression (Primary Linear Candidate):** Evaluates linear class separation across standardized academic and lifestyle predictors (`C` regularization tuning).
3. **Support Vector Machine (SVM):** Evaluates linear and radial basis function (`RBF`) decision boundaries with probability calibration (`C`, `kernel`).
4. **k-Nearest Neighbors (k-NN):** Evaluates distance-based local neighborhood classification (`n_neighbors`, `weights`).

The top-performing model on cross-validation and held-out test metrics (**Test Accuracy**, **Macro F1-Score**, **Macro Precision**, **Macro Recall**, and **Macro ROC-AUC**) is serialized as `stress_model_pipeline.joblib` for production inference.

### 5. Platform
- **Platform Type:** Web Application (responsive desktop and mobile browser support).
- **Technology Stack:** Python 3, Scikit-Learn, Pandas, NumPy, and Streamlit for the interactive user interface, hosted publicly on Render (Free Tier) via GitHub (`Shalem-6605`) continuous deployment.
- **Privacy & Ethical Architecture:** Built in compliance with the Data Privacy Act of 2012 (RA 10173)—all user inputs are processed transiently in memory without database storage or logging, accompanied by a clear disclaimer that predictions are derived from synthetic coursework data for educational purposes only.

### 6. Group Members and Proposed Contributions

| Group Member | Assigned Contribution | Percentage |
| :--- | :--- | :---: |
| **Gelyn Socoral** | Exploratory data analysis (EDA) and data preprocessing. | 20% |
| **Kurt Chester Jalandoni** | Model development, training, hyperparameter tuning, and Deployment. | 20% |
| **Rinamae Germanilo** | Model evaluation metrics and feature interpretability. | 20% |
| **Hannah Shalmmy Esmael** | Project coordination, GitHub repository management, and Deployment. | 20% |
| **Jolene Acse** | Technical Report and IMRaD report compilation. | 20% |
| **TOTAL** | | **100%** |

---

## Repository Structure

```text
student-stress-predictor/
├── S5_student_stress_level.csv       # Synthetic dataset (2,200 rows x 14 columns)
├── training.ipynb                    # Complete EDA, preprocessing, tuning & evaluation notebook
├── app.py                            # Streamlit web application
├── stress_model_pipeline.joblib      # Serialized Scikit-Learn preprocessing + Logistic Regression model
├── requirements.txt                  # Python dependencies for local and Render deployment
└── README.md                         # Project documentation and setup instructions
