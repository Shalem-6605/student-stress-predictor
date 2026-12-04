# Student Stress Level Early-Detection Web Application

A machine learning web application built with **Scikit-Learn** and **Streamlit** that classifies student stress levels (`Low`, `Moderate`, `High`) based on academic workload, daily habits, physiological indicators, and psychosocial support using `S5_student_stress_level.csv`.

- **Live Deployed App:** `[Paste your Render URL here, e.g., https://student-stress-predictor.onrender.com]`
- **Course & Section:** `[Insert Course Code, Year & Section]`
- **Group Members:** `[Member 1]`, `[Member 2]`, `[Member 3]`, `[Member 4]`, `[Member 5]`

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
