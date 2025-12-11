import streamlit as st
import pickle
import numpy as np
with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)
st.title("🏠 House Price Prediction App")
st.write("Enter the details below to predict house price!")
sqft = st.number_input("Square Footage", min_value=500, max_value=6000, value=1500)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
age = st.number_input("Age of House (years)", min_value=0, max_value=100, value=10)
if st.button("Predict Price"):
    input_data = np.array([[sqft, bedrooms, age]])
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Price: ${round(prediction, 2)}")
    