import streamlit as st
import pandas as pd
from backend import predict_fraud

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.markdown("Enter Time & Amount, and system will use dataset features for prediction.")

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv('D:\\1- Noor\\2-SMIT\\7-AI and Data Science\\MidExam\\creditcard.csv')
    return data

data = load_data()

# -------------------------
# USER INPUT
# -------------------------
st.subheader("User Input")

time = st.number_input("Time", value=0.0)
amount = st.number_input("Amount", value=0.0)

# Select random row from dataset for V1-V28
st.subheader("Dataset Feature Source")

row_index = st.number_input(
    "Select Dataset Row for V1-V28 Features",
    min_value=0,
    max_value=len(data)-1,
    value=0
)

sample_row = data.iloc[row_index]

# Extract V1-V28 only
v_features = sample_row[[f"V{i}" for i in range(1, 29)]].values.tolist()

# Show selected row info
st.write("Selected Dataset Row (V1-V28 source):")
st.dataframe(sample_row.to_frame().T)

# -------------------------
# PREDICTION
# -------------------------
if st.button("Predict Fraud"):

    # Build input in correct order
    transaction_data = [time]
    transaction_data.extend(v_features)
    transaction_data.append(amount)

    result = predict_fraud(transaction_data)

    st.subheader("Prediction Result")

    if "Fraudulent" in result:
        st.error(result)
    else:
        st.success(result)

    st.write("Total Features Used:", len(transaction_data))