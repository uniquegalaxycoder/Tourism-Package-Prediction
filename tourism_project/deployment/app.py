
import os
import streamlit as st
import pandas as pd
import joblib

# load the trained pipeline
model_path = os.path.join(os.path.dirname(__file__), "identifying_potential_customers_model_v1.joblib")
model = joblib.load(model_path)

CLASSIFICATION_THRESHOLD = 0.45   

st.title("Wellness Tourism Package Prediction")
st.write("""
This application identifies potential customers who are likely to purchase the
Wellness Tourism Package. Enter the customer details below to get a prediction.
""")

Age = st.number_input("Customer Age", 18, 100, 30)
TypeofContact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
CityTier = st.selectbox("City Tier", [1, 2, 3])
Gender = st.selectbox("Gender", ["Male", "Female"])
MaritalStatus = st.selectbox("Marital Status", ["Married", "Unmarried", "Divorced"])
Passport = st.selectbox("Passport (0: No, 1: Yes)", [0, 1])
OwnCar = st.selectbox("Own Car (0: No, 1: Yes)", [0, 1])
Occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
Designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
MonthlyIncome = st.number_input("Monthly Income", 1000, 10000000, 20000)
NumberOfPersonVisiting = st.number_input("Total number of people accompanying on the trip", 1, 10, 2)
NumberOfChildrenVisiting = st.number_input("Number of children (below 5) accompanying on the trip", 0, 5, 0)
NumberOfTrips = st.number_input("Average number of trips per year", 0, 100, 2)
PreferredPropertyStar = st.selectbox("Preferred hotel rating (stars)", [3, 4, 5])

# column names MUST match the training data exactly
input_data = pd.DataFrame([{
    "Age": Age,
    "TypeofContact": TypeofContact,
    "CityTier": CityTier,
    "Occupation": Occupation,
    "Gender": Gender,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "PreferredPropertyStar": PreferredPropertyStar,
    "MaritalStatus": MaritalStatus,
    "NumberOfTrips": NumberOfTrips,
    "Passport": Passport,
    "OwnCar": OwnCar,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "Designation": Designation,
    "MonthlyIncome": MonthlyIncome,
}])

if st.button("Predict Customer Type"):
    probability = model.predict_proba(input_data)[0, 1]
    prediction = int(probability >= CLASSIFICATION_THRESHOLD)
    result = "High Propensity" if prediction == 1 else "Low Propensity (Nurture with marketing campaigns)"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
    st.write(f"Purchase probability: {probability:.2%}")
