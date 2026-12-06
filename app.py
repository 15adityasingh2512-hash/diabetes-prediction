import streamlit as st
import pickle
import numpy as np

with open("model.pkl","rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Diabetes Prediction")
st.title("Diabetes Prediction System")
st.write("BCA Project - Aditya Singh")

glucose = st.number_input("Glucose", 0, 300, 120)
bp = st.number_input("Blood Pressure", 0, 200, 70)
bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
age = st.number_input("Age", 1, 100, 30)

if st.button("Predict"):
    data = np.array([[glucose, bp, bmi, age]])
    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0][1]*100
    if pred == 1:
        st.error(f"Diabetic - Risk: {proba:.1f}%")
        st.write("Report: Glucose / BMI high hai, doctor se consult karein.")
    else:
        st.success(f"Non-Diabetic - Risk: {proba:.1f}%")
        st.write("Report: Sab normal hai, healthy diet maintain rakhein.")
