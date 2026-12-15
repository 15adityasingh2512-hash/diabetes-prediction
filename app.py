import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI-Based Diabetes Prediction System")
st.title("AI-Based Diabetes Prediction System")
st.write("Enter the details to check Diabetes Risk")

# Inputs
glucose = st.number_input("Glucose", 0, 300, 120)
bp = st.number_input("Blood Pressure", 0, 200, 70)
bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
age = st.number_input("Age", 0, 120, 30)

# Model ko live train kar rahe hai - pickle ka error nahi aayega
@st.cache_resource
def train_model():
   url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
df = pd.read_csv(url, names=cols)
    X = df[['Glucose','BloodPressure','BMI','Age']]
    y = df['Outcome']
    model = RandomForestClassifier()
    model.fit(X, y)
    return model

model = train_model()

if st.button("Predict"):
    data = [[glucose, bp, bmi, age]]
    result = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1] * 100

    if result == 1:
        st.error(f"Diabetic - Risk: {prob:.1f}%")
        st.write("Please consult a doctor.")
    else:
        st.success(f"Non-Diabetic - Risk: {prob:.1f}%")
        st.write("You are safe, maintain healthy lifestyle.")
