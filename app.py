import streamlit as st
import pickle
import pandas as pd

# -----------------------------
# Load model and scaler
# -----------------------------
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Placement Predictor",
    page_icon="🎓",
    layout="centered"
)

# -----------------------------
# Header
# -----------------------------
st.title("🎓 Student Placement Predictor")

st.markdown(
    "### Predict your placement outcome using **CGPA** and **IQ**."
)

st.divider()

# -----------------------------
# Input section
# -----------------------------
st.subheader("📊 Enter Your Details")

col1, col2 = st.columns(2)

with col1:
    cgpa = st.number_input(
        "CGPA",
        min_value=0.0,
        max_value=10.0,
        value=7.0,
        step=0.1
    )

with col2:
    iq = st.number_input(
        "IQ",
        min_value=50,
        max_value=200,
        value=100,
        step=1
    )

st.write("")

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Placement", use_container_width=True):

    # Feature names must match the names used during training
    input_data = pd.DataFrame(
        [[cgpa, iq]],
        columns=["cgpa", "iq"]
    )

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    # Placement probability
    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()

    st.subheader("📌 Prediction Result")

    if prediction[0] == 1:
        st.success("🎉 You are predicted to be PLACED!")
    else:
        st.error("😕 You are predicted to be NOT PLACED.")

    st.metric(
        "Placement Probability",
        f"{probability * 100:.2f}%"
    )

# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "⚠️ This prediction is based on a machine learning model "
    "trained on the provided dataset and should not be considered "
    "a guarantee of actual placement."
)