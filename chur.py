import streamlit as st
import joblib
import numpy as np

model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Churn Prediction")

tenure = st.number_input("Tenure", 0)
monthly = st.number_input("Monthly Charges", 0.0)
total = st.number_input("Total Charges", 0.0)

if st.button("Predict"):
    X = scaler.transform([[tenure, monthly, total]])
    pred = model.predict(X)

    st.success("No Churn" if pred[0]==0 else "Churn")
