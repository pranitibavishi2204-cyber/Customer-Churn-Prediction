
import streamlit as st
import pandas as pd
import pickle

# Load saved ML files
with open("churn_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("churn_imputer.pkl", "rb") as f:
    imputer = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)
    
with open("category_levels.pkl", "rb") as f:
    category_levels = pickle.load(f)


# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a telecom customer "
    "is likely to leave the company."
)

st.divider()

st.subheader("Enter Customer Details")

# Customer information
gender = st.selectbox(
    "Gender", ["Male", "Female"]
)

senior = st.selectbox(
    "Senior Citizen", [0, 1]
)

partner = st.selectbox(
    "Has Partner?", ["Yes", "No"]
)

dependents = st.selectbox(
    "Has Dependents?", ["Yes", "No"]
)

tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=72,
    value=12
)

phone = st.selectbox(
    "Phone Service", ["Yes", "No"]
)

multiple = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

tech = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox(
    "Paperless Billing", ["Yes", "No"]
)

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=840.0
)

# Prediction button
if st.button("Predict Customer Churn"):

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

     # Apply original training categories
    for col in category_levels:
        if col in customer.columns:
            customer[col] = pd.Categorical(
                customer[col],
                categories=category_levels[col]
            )

    # Convert categorical data
    categorical_input_columns = [
        col for col in category_levels
        if col in customer.columns
    ]

    customer_encoded = pd.get_dummies(
        customer,
        columns=categorical_input_columns,
        drop_first=True
    )

    # Match training feature columns
    customer_encoded = customer_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Handle missing values
    customer_ready = imputer.transform(customer_encoded)

    # Predict
    prediction = model.predict(customer_ready)[0]

    if prediction == 1:
        st.error("Customer is predicted to churn.")
    else:
        st.success("Customer is predicted to stay.")

    st.caption(
        "This is a machine learning prediction, "
        "not a guarantee of customer behaviour."
    )
