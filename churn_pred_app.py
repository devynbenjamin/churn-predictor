import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="Churn Predictor", page_icon="📉")

# Load the saved model (churn_predictor.pkl must be in the same folder as this file)
with open("churn_predictor.pkl", "rb") as file:
    model = pickle.load(file)

# The 7 features, in the SAME order and with the SAME encoding used to train the model
FEATURES = ["SeniorCitizen", "Partner", "tenure", "Contract",
            "InternetService", "PaperlessBilling", "MonthlyCharges"]

# Function to make predictions
def predict_churn(model, features):
    customer = pd.DataFrame([features], columns=FEATURES)
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]
    return prediction, probability

# Streamlit app
def main():
    st.title("Customer Churn Predictor")
    st.subheader("Built by Devyn Benjamin")
    with st.sidebar:
        st.header("ℹ️ About this app")
        st.write("Data: IBM Telco Customer Churn sample (7,043 customers)")
        st.write("Model: Decision Tree classifier")
        st.write("Test accuracy: 79%")
    st.write("Enter the customer's details below to predict whether the customer will leave (churn):")

    # Input fields
    senior = st.radio("Senior citizen (65 or older)?", ("No", "Yes"))
    partner = st.radio("Has a partner?", ("No", "Yes"))
    tenure = st.number_input("Tenure (months with the company)", min_value=0, max_value=72, step=1, value=12)
    contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["No", "DSL", "Fiber optic"])
    paperless = st.radio("Paperless billing?", ("No", "Yes"))
    monthly = st.number_input("Monthly charges (USD)", min_value=0.0, max_value=200.0, step=0.01, value=70.0)

    # Convert the inputs to the numeric codes the model was trained with
    yes_no = {"No": 0, "Yes": 1}
    contract_code = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    internet_code = {"No": 0, "DSL": 1, "Fiber optic": 2}

    # Prepare features for prediction (same order as FEATURES)
    features = [yes_no[senior], yes_no[partner], tenure, contract_code[contract],
                internet_code[internet], yes_no[paperless], monthly]

    # Prediction
    if st.button("Predict"):
        prediction, probability = predict_churn(model, features)
        result = "Likely to CHURN" if prediction == 1 else "Likely to STAY"
        if prediction == 1:
            st.error("⚠️ Likely to CHURN")
        else:
            st.success("✅ Likely to STAY")
        st.metric("Estimated churn probability", f"{probability:.0%}")
        st.progress(float(probability))
        if prediction == 1:
            st.info("💡 Suggestion: offer this customer a discounted one-year contract to keep them.")
        else:
            st.info("💡 Low risk: keep up regular service and check-ins.")

    st.divider()
    st.caption("BSAN 6500 · Fall 2026 · Devyn Benjamin")

if __name__ == "__main__":
    main()
