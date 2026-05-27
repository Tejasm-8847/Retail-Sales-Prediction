import streamlit as st
import joblib
import numpy as np

# Load models
lr_model = joblib.load('linear_regression_model.pkl')
rf_model = joblib.load('random_forest_model.pkl')
xgb_model = joblib.load('xgboost_model.pkl')

# App title
st.title("Retail Store Sales Prediction")

# Select ML model
model_choice = st.selectbox(
    "Select Prediction Model",
    ["Linear Regression", "Random Forest", "XGBoost"]
)

# User inputs
customers = st.number_input(
    "Enter Number of Customers",
    min_value=0
)

promo = st.selectbox(
    "Promo Running?",
    ["No", "Yes"]
)

month = st.selectbox(
    "Select Month",
    [
        "January", "February", "March",
        "April", "May", "June",
        "July", "August", "September",
        "October", "November", "December"
    ]
)

day = st.selectbox(
    "Select Day Of Week",
    [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday",
        "Sunday"
    ]
)

# Convert Promo to numeric
promo_value = 1 if promo == "Yes" else 0

# Convert Month to numeric
month_dict = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12
}

month_value = month_dict[month]

# Convert Day to numeric
day_dict = {
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
    "Sunday": 7
}

day_value = day_dict[day]

# Prediction button
if st.button("Predict Sales"):

    # Prepare input data
    input_data = np.array([
        [customers, promo_value, month_value, day_value]
    ])

    # Select model
    if model_choice == "Linear Regression":
        prediction = lr_model.predict(input_data)

    elif model_choice == "Random Forest":
        prediction = rf_model.predict(input_data)

    else:
        prediction = xgb_model.predict(input_data)

    # Display prediction
    st.success(
        f"Predicted Sales: ₹{prediction[0]:.2f}"
    )