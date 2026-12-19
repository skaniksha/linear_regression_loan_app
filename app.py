import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "full_pipeline"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


model = load_model()

st.title("Loan Approval Prediction")

married = st.selectbox("Married", ["Yes", "No"])
education = st.selectbox("Education", ["Graduate", "Not Graduate", "HSC"])
applicant_income = st.number_input("Applicant Income", min_value=0.0, value=5000.0, step=100.0)
loan_amount = st.number_input("Loan Amount", min_value=0.0, value=128.0, step=1.0)
credit_history = st.selectbox("Credit History", [1.0, 0.0])

if st.button("Predict"):
    test = pd.DataFrame(
        [[married, education, applicant_income, loan_amount, credit_history]],
        columns=["Married", "Education", "ApplicantIncome", "LoanAmount", "Credit_History"],
        index=["input"],
    )
    prediction = model.predict(test)[0]
    st.success(f"Predicted loan status score: {prediction:.3f}")
