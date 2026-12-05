# Student Stress Level Early-Detection Web Application

A machine learning web application built with **Scikit-Learn** and **Streamlit** that classifies student stress levels (`Low`, `Moderate`, `High`) based on academic workload, daily habits, physiological indicators, and psychosocial support using `S5_student_stress_level.csv`.

- **Live Deployed App:** `https://student-stress-predictor-bw4n.onrender.com`
- **Course & Section:** `BSCS 4B`
- **Group Members:** `Hannah Shalmmy Esmael`, `Kurt Chester Jalandoni`, `Jolene Acse`, `Gelyn Socoral`, `Rinamae Germanilo`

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
