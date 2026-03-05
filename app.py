import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("chocolate_model.pkl", "rb"))

st.title("🍫 Chocolate Sales Prediction App")

st.write("Predict Total Chocolate Sales using Linear Regression")

# User inputs
units = st.number_input("Units Sold", min_value=0)
price = st.number_input("Unit Price")
discount = st.number_input("Discount Percent")
marketing = st.number_input("Marketing Spend")
visitors = st.number_input("Store Visitors")

# Prediction
if st.button("Predict Sales"):

    input_data = np.array([[units, price, discount, marketing, visitors]])
    prediction = model.predict(input_data)

    st.success(f"Predicted Total Sales: ₹{prediction[0]:.2f}")