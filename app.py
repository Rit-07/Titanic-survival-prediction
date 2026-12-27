import streamlit as st
import pickle
import pandas as pd

# Load model
with open("titanic_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("🚢 Titanic Survival Prediction")
st.write("Predict passenger survival using Machine Learning")

# User inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])

age = st.number_input("Age", 1, 100, 25)

sibsp = st.number_input("Siblings / Spouses", 0, 10, 0)

parch = st.number_input("Parents / Children", 0, 10, 0)

fare = st.number_input("Ticket Fare", 0.0, 600.0, 7.25)

sex = st.selectbox("Gender", ["Male", "Female"])

embarked = st.selectbox(
    "Embarked",
    ["Cherbourg", "Queenstown", "Southampton"]
)

# Prediction button
if st.button("Predict Survival"):

    passenger = pd.DataFrame([{
        'Pclass': pclass,
        'Age': age,
        'SibSp': sibsp,
        'Parch': parch,
        'Fare': fare,
        'Sex_male': 1 if sex == "Male" else 0,
        'Embarked_Q': 1 if embarked == "Queenstown" else 0,
        'Embarked_S': 1 if embarked == "Southampton" else 0
    }])

    prediction = model.predict(passenger)

    if prediction[0] == 1:
        st.success("Passenger Survived!")
    else:
        st.error("Passenger Not Survived!")