import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# Page Config

st.set_page_config(page_title="Diabetes Predictor", page_icon="🩺", layout="centered")


# Custom Styling

st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 16px;
        border-radius: 10px;
        padding: 10px 24px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    </style>
""", unsafe_allow_html=True)


# Title

st.title("🩺 Diabetes Prediction System")
st.markdown("### Predict diabetes risk using Machine Learning")

st.write("---")


# Load Dataset

df = pd.read_csv("diabetes.csv")

# Data Cleaning
cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in cols:
    df[col] = df[col].replace(0, df[col].median())

# Features & Target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)


# Input Section (Columns Layout)

st.subheader("📋 Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose", 0)
    blood_pressure = st.number_input("Blood Pressure", 0)
    skin_thickness = st.number_input("Skin Thickness", 0)

with col2:
    insulin = st.number_input("Insulin", 0)
    bmi = st.number_input("BMI", 0.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0)
    age = st.number_input("Age", 1)

st.write("---")


# Prediction

if st.button("🔍 Predict Now"):

    input_data = np.array([[pregnancies, glucose, blood_pressure,
                            skin_thickness, insulin, bmi, dpf, age]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)[0][1]

    st.subheader("📊 Result")

    if prediction[0] == 1:
        st.error(f"⚠️ High Risk of Diabetes\n\nProbability: {prob:.2f}")
    else:
        st.success(f"✅ Low Risk of Diabetes\n\nProbability: {prob:.2f}")

    # Progress Bar
    st.progress(int(prob * 100))


# Footer

st.write("---")
st.caption("Built with ❤️ using Streamlit | Logistic Regression Model")