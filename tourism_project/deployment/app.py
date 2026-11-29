
import os
import streamlit as st
import pandas as pd
import joblib

# loading model by the pipeline
model_path = os.path.join(os.path.dirname(__file__),"identifying_potential_customers_model_v1.joblib")
model = joblib.load(model_path)

st.title("Customer Churn Prediction [Potential Customer Identification]")
st.write("""
This application predicts or identify the potential Customers who likelyhood will purchase or not.
enter the data below to get a prediction
""")

Customer_Age = st.number_input("Customer Age", 1, 100)
TypeofContact = st.select_box("Contact Type", ["Self Enquiry", "Company Invited"])
CityTier = st.number_input("Tier City", 1, 5, 1)
Gender = st.select_box("Gender", ["Male", "Female"])
MaritalStatus = st.select_box("Martial Status", ["Married", "Unmarried", "Divorced"])
Passport = st.select_box("Passport [0: No, 1: Yes]", [0, 1])
OwnCar = st.select_box("Own Car [0: No, 1: Yes]", [0, 1])
Occupation = st.select_box("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
Designation =  st.select_box("Designation", ["VP", "AVP", "Senior Manager", "Manager", "Executive"])
MonthlyIncome = st.number_input("Monthly Income", 1000, 10000000)
NumberOfPersonVisiting = st.number_input("Total number of people accompanying on the trip", 1, 10000)
NumberOfChildrenVisiting = st.number_input("Total number of Children accompanying on the trip", 0, 5)
NumberOfTrips = st.number_input("How many trips had with us in the past", 0, 100)
PreferredPropertyStar = st.number_input("Preferred hotel rating", 1, 7)


input_data = pd.DataFrame([{
    "Customer Age" : Customer_Age,
    "Contact Type" : TypeofContact,
    "City Tier" : CityTier,
    "Gender" : Gender,
    "Martial Status" : MaritalStatus,
    "Passport" : Passport,
    "Own Car" : OwnCar,
    "Occupation" : Occupation,
    "Designation" : Designation,
    "Monthly Income" : MonthlyIncome,
    "Total number of people accompanying on the trip" : NumberOfPersonVisiting,
    "Total number of Children accompanying on the trip" : NumberOfChildrenVisiting,
    "How many trips had with us in the past" : NumberOfTrips,
    "Preferred hotel rating" : PreferredPropertyStar
}])

if st.button("Predict Customer Type"):
  prediction = model.predict(input_data)[0]
  result = "High Propensity" if prediction == 1 else "Low Propensity (Nurture with marketing campaigns)"
  st.subheader("Prediction Result:")
  st.success(f"The model predicts: **{result}**")
